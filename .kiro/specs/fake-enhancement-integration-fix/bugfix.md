# Bugfix Requirements Document

## Introduction

Image Enchanter saat ini menghasilkan output yang **tidak valid sebagai image enhancer**. Ini adalah **fake enhancement** — hanya re-export JPG ke PNG tanpa upscaling nyata. Meskipun komponen QualityScorer, EnhancementValidator, dan Exporter sidecar JSON sudah diimplementasi dalam spec `image-enchanter-critical-fixes`, integrasi end-to-end belum benar sehingga:

1. **Output dimensi tidak berubah** — Input 907 × 2048 dengan scale 4x menghasilkan output 907 × 2048 (seharusnya 3628 × 8192)
2. **Metadata tidak dikirim** — Semua field di sidecar JSON bernilai null (scale_factor, preset, backend, model, input_size, output_size, quality_score)
3. **QualityScorer tidak dipanggil** — quality_score null membuktikan QualityScorer tidak dijalankan
4. **Validasi tidak memblokir** — Output fake enhancement tidak terdeteksi dan tidak gagal

Bug ini bersifat **CRITICAL** karena aplikasi tidak berfungsi sebagai image enhancer — output hanya konversi format tanpa enhancement nyata.

---

## Bug Analysis

### Current Behavior (Defect)

**1. Dimensi Output Tidak Berubah**

1.1 WHEN user memproses gambar 907 × 2048 dengan scale factor 4x THEN sistem menghasilkan output dengan dimensi yang sama 907 × 2048 (tidak ada upscaling)

1.2 WHEN user memproses gambar dengan scale factor 2x atau 4x THEN sistem menghasilkan output dengan dimensi yang sama dengan input (fake enhancement)

**2. Metadata Tidak Terkirim ke Exporter**

1.3 WHEN job selesai diproses dan exporter dipanggil THEN parameter `enhancement_meta` tidak dikirim ke `exporter.export()`

1.4 WHEN job selesai diproses dan exporter dipanggil THEN parameter `quality_report` tidak dikirim ke `exporter.export()`

1.5 WHEN sidecar JSON ditulis THEN semua field metadata (scale_factor, preset, backend, model, input_size, output_size) bernilai null

**3. QualityScorer Tidak Dipanggil**

1.6 WHEN pipeline selesai memproses gambar THEN QualityScorer tidak dipanggil untuk menghitung quality report

1.7 WHEN sidecar JSON ditulis THEN field quality_score bernilai null karena QualityScorer tidak dijalankan

**4. Validasi Dimensi Tidak Ada**

1.8 WHEN pipeline menghasilkan output dengan dimensi yang sama dengan input padahal scale_factor > 1 THEN tidak ada validasi yang mendeteksi dan menggagalkan job

1.9 WHEN fake enhancement terjadi (dimensi tidak berubah) THEN job tetap berstatus COMPLETED tanpa error

---

### Expected Behavior (Correct)

**1. Dimensi Output Harus Sesuai Scale Factor**

2.1 WHEN user memproses gambar dengan scale factor 2x THEN sistem SHALL menghasilkan output dengan dimensi 2× dari input (width × 2, height × 2)

2.2 WHEN user memproses gambar dengan scale factor 4x THEN sistem SHALL menghasilkan output dengan dimensi 4× dari input (width × 4, height × 4)

2.3 WHEN pipeline menghasilkan output dengan dimensi yang tidak sesuai scale factor THEN sistem SHALL menggagalkan job dengan status FAILED dan error message yang jelas

**2. Metadata Lengkap Dikirim ke Exporter**

2.4 WHEN job selesai diproses THEN sistem SHALL membuat dict `enhancement_meta` dengan keys: scale_factor, preset, backend, model, input_size (dict dengan width/height), output_size (dict dengan width/height)

2.5 WHEN exporter dipanggil THEN sistem SHALL mengirim parameter `enhancement_meta` dan `quality_report` ke `exporter.export()`

2.6 WHEN sidecar JSON ditulis THEN semua field metadata SHALL terisi dengan nilai yang benar (tidak ada null)

**3. QualityScorer Wajib Dipanggil**

2.7 WHEN pipeline selesai memproses gambar THEN sistem SHALL memanggil `QualityScorer().score(input_image, output_image, scale_factor)` untuk menghasilkan quality report

2.8 WHEN QualityScorer mendeteksi fake enhancement (verdict == "FAILED_FAKE_ENHANCEMENT") THEN sistem SHALL menggagalkan job dengan status FAILED

2.9 WHEN sidecar JSON ditulis THEN field quality_score SHALL berisi semua metrik dari QualityReport (detail_score, sharpness_score, noise_score, artifact_score, naturalness_score, color_score, enhancement_score, verdict, notes)

**4. Validasi Dimensi Hard**

2.10 WHEN pipeline selesai memproses gambar THEN sistem SHALL memvalidasi bahwa `output.shape[0] == input.shape[0] * scale_factor` dan `output.shape[1] == input.shape[1] * scale_factor`

2.11 WHEN validasi dimensi gagal THEN sistem SHALL raise RuntimeError dengan pesan yang jelas menyebutkan expected dimensions vs actual dimensions

---

### Unchanged Behavior (Regression Prevention)

**1. Export Gambar Tetap Berhasil**

3.1 WHEN job berhasil diproses dengan output valid THEN sistem SHALL CONTINUE TO menyimpan gambar output ke disk dengan format yang benar

3.2 WHEN sidecar JSON gagal ditulis THEN sistem SHALL CONTINUE TO menyelesaikan export gambar utama tanpa error (sidecar JSON bersifat opsional)

**2. Backend Fallback Tetap Berfungsi**

3.3 WHEN backend GPU gagal THEN sistem SHALL CONTINUE TO melakukan fallback ke CPU backend dan retry job

3.4 WHEN backend fallback terjadi THEN sistem SHALL CONTINUE TO emit signal `backend_fallback` untuk notifikasi user

**3. Job Failure Tidak Menghentikan Batch**

3.5 WHEN satu job gagal dalam batch THEN sistem SHALL CONTINUE TO memproses job lainnya tanpa berhenti

3.6 WHEN job gagal THEN sistem SHALL CONTINUE TO emit signal `job_failed` dengan job_id dan error_message

**4. Resource Warning Tetap Berfungsi**

3.7 WHEN resource estimation melebihi threshold THEN sistem SHALL CONTINUE TO emit signal `resource_warning` sebelum processing

3.8 WHEN scale factor 8x digunakan THEN sistem SHALL CONTINUE TO menampilkan warning resource

**5. Tile Processing Tetap Berfungsi**

3.9 WHEN gambar besar diproses dengan tiling THEN sistem SHALL CONTINUE TO split, process, dan merge tiles dengan benar

3.10 WHEN tile processing selesai THEN sistem SHALL CONTINUE TO menghasilkan output dengan dimensi yang benar sesuai scale factor

**6. Alpha Channel Handling Tetap Berfungsi**

3.11 WHEN input gambar RGBA diproses THEN sistem SHALL CONTINUE TO memisahkan alpha channel sebelum processing dan menggabungkannya kembali setelah selesai

3.12 WHEN output format JPG dipilih untuk input RGBA THEN sistem SHALL CONTINUE TO drop alpha channel saat export

---

# CRITICAL BUG — Report Claims Upscale, Actual File Still Original Size

Update terbaru memperbaiki metadata null dan scoring gate, tapi output aktual masih salah.

## Evidence

Actual files received:

```text
Original: 907x2048
Enhanced: 907x2048
```

But report JSON claims:

```json
{
  "scale_factor": 2,
  "input_size": {"width": 2880, "height": 6496},
  "output_size": {"width": 5760, "height": 12992}
}
```

This proves report metadata does not match the real saved/exported file.

## Required Fix

### 1. Validate actual saved file immediately after export

In `JobWorker._execute()`, after:

```python
output_path = exporter.export(...)
```

add saved-file validation with PIL.

### 2. Do not write report before saved-file validation

Correct flow:

```text
pipeline.process()
-> validate result_np shape
-> export output file
-> reopen output file from disk
-> validate actual saved dimensions
-> write sidecar JSON using actual saved dimensions
-> mark job completed
```

### 3. Report must use actual saved file dimensions

Never trust only `result_np.shape`; `enhancement_meta["output_size"]` must be rebuilt from `Image.open(output_path).size`.

### 4. Add final output path logging

```python
logger.info("Exported output path: %s", output_path)
logger.info("Actual exported size: %sx%s", img.size[0], img.size[1])
```

### 5. Detect wrong file selection in UI

If the app displays or uploads output file, ensure it uses `job.output_path`, not `source_path`, `preview_path`, `temporary_preview_path`, or `resized_display_path`.

```python
logger.info("UI selected output file: %s", job.output_path)
```

### 6. Add regression test

`test_actual_saved_file_matches_report_size()` must open the actual output file with PIL and assert report `output_size` equals the physical saved file size.

### 7. Hard fail if actual saved file stays original size

```python
if saved_w == image_np.shape[1] and saved_h == image_np.shape[0] and job.scale_factor > 1:
    raise RuntimeError(
        "Fake enhancement detected: saved file has same dimensions as input."
    )
```

## Done Criteria

This bug is fixed only if:

- actual enhanced file is physically 2x or 4x when opened with PIL
- report JSON output_size equals actual saved file size
- UI displays the same file as report output path
- exported file with original dimensions is marked FAILED
- no COMPLETED job can produce a 907x2048 enhanced file when scale_factor=2

Status final: pipeline metadata sudah membaik, tapi output file aktual masih belum enhanced.
