# Research Pipeline Audit — Silukman Image Enhancer

**Branch audited**: `main`  
**Audit date**: 2026-07-25  
**Auditor**: Antigravity (code read — no behavior changed)

---

## 1. Actual Data-Flow Diagram

```
INPUT FILE (disk)
    │
    ▼
enhance.py → _read_image()
    PIL.Image.open() → np.array(img.convert("RGB")).astype(np.float32) / 255.0
    │  Result: float32 HWC [0,1] numpy array — never saved anywhere at this stage
    │
    ▼
app/analyzer.py → Analyzer.analyze(image)
    │  Detects: image_type, has_faces, has_thin_text, noise_level, blur_level
    │
    ▼
app/core/routing.py → choose_preset_for_image()
    │  Rule-based: portrait → "Portrait Natural", anime → "Anime Clean", etc.
    │  No model evaluation — pure rule table lookup
    │
    ▼
app/model_resolver.py → select_model()
    │  Priority: preset.model_candidates → requested_model → installed real models
    │             → resize fallback (only if allowed)
    │  Returns: (model_path, backend_type, config_dict)
    │
    ▼
enhance.py → _backend_from_config()
    │  Instantiates BackendInterface:
    │  - OnnxDirectMLBackend (primary GPU path)
    │  - OnnxCPUBackend (CPU ONNX)
    │  - OpenCVSRBackend (OpenCV DNN)
    │
    ▼
pipeline/pipeline.py → Pipeline.process()
    │  Routing inside process():
    │  ┌─────────────────────────────────────────────────────────────────┐
    │  │  _resize_for_fast_preset()  ← runs first if fast_max_input_side │
    │  │    └─ internally calls process() recursively (flag guard)        │
    │  │                                                                   │
    │  │  If DirectML AND image fits tile:                                │
    │  │    → _process_image_directml_fast()                              │
    │  │                                                                   │
    │  │  If DirectML AND image needs tiling:                             │
    │  │    → _process_directml_tiled()                                   │
    │  │                                                                   │
    │  │  If non-DirectML AND auto_tile AND TileManager available:        │
    │  │    → sequential or parallel _process_image() per tile            │
    │  │                                                                   │
    │  │  Default:                                                         │
    │  │    → _process_image()                                             │
    │  └─────────────────────────────────────────────────────────────────┘
    │
    ▼  (raw tensor output from backend.run())
    │
    ▼
inference/onnx_sr.py → run_onnx_sr()  ← FIRST CONVERSION FROM RAW TENSOR
    │  session.run() → 4D NCHW/NHWC tensor (float32)
    │  _to_hwc() → HWC numpy [0,1] float32
    │  crop padded region → clip & nan_to_num
    │  Returns: float32 HWC [0,1] — "raw AI output"
    │
    ▼ (still inside pipeline)
    ▼
pipeline/pipeline.py → _adapt_scale_output()
    │  If scale_adapter used: resize to target scale with Lanczos/AREA
    │
    ▼
Post-processing chain (MODIFIES raw AI output IN-PLACE via reassignment):
    │
    ├─ _apply_directml_postprocess()  (DirectML path only)
    │    ├─ _apply_detail_enhancement()   (edge-aware unsharp mask)
    │    ├─ _apply_mild_post_sharpen()    (edge-weighted highpass)
    │    └─ _apply_noise_control()        (bilateral filter)
    │
    ├─ _apply_mode_specific_postprocess()  (all paths, real AI only)
    │    ├─ PHOTO:  denoise → detail → edge_enhancement → sharpen → face_safe_blend
    │    ├─ ANIME:  color_cleanup → edge_enhancement → mild_sharpen
    │    ├─ TEXT_UI: deblur → edge_enhancement → sharpen (aggressive)
    │    ├─ COMPRESSED_RECOVERY: artifact_reduction → texture_recovery → detail → sharpen
    │    ├─ OLD_PHOTO: texture_recovery → color_cleanup → detail → denoise
    │    └─ TRANSPARENT_PNG: mild detail only
    │
    └─ _preserve_portrait_baseline()  (face_safe presets only)
         │  blend = baseline * 0.98 + ai * 0.02
         │  ← This is the critical face-safe overwrite point
         │  Raw AI contribution reduced to 2% on portrait presets
    │
    ▼
enhance.py → result (float32 HWC [0,1])
    │  ← This is what QualityScorer sees. NOT raw AI output.
    │
    ▼
app/quality_scorer.py → QualityScorer.score(before=image, after=result)
    │  Computes: detail_score, sharpness_score, noise_score, artifact_score,
    │            naturalness_score, color_score, enhancement_score
    │  Also computes: sharpness_delta, edge_detail_delta, texture_delta
    │  Assigns verdict via _assign_gated_verdict()
    │  ← QualityScorer does NOT decide whether to save AI or baseline
    │  ← It only produces a QualityReport (metadata/scoring)
    │
    ▼
pipeline/exporter.py → Exporter.export()
    │
    ├─ Step 1: _to_pil() → PIL Image from float32 array
    ├─ Step 2: _save() → write AI output to disk  ← FIRST WRITE TO DISK
    ├─ Step 3: _validate_saved_file() → reopen and check dimensions
    ├─ Step 4: _compare_to_bicubic() → generate bicubic and compare
    │           └─ _detail_gain_score(), _crop_comparison_to_bicubic()
    ├─ Step 5: _write_comparison_artifacts() → save comparison/ directory
    ├─ Step 6: _build_final_verdict()  ← THE ACTUAL QUALITY GATE DECISION
    │
    ├─ Step 7: _should_use_safe_resize_output(verdict)?
    │    IF YES (verdict is AI_NOT_BETTER_THAN_RESIZE, AI_FACE_TOO_PLASTIC, etc.):
    │    │  _safe_resize_array() → PIL.Image.open(source) → BICUBIC resize
    │    │  _save() → OVERWRITE the file written in Step 2 with bicubic
    │    │            ← SECOND WRITE = PHYSICAL OVERWRITE OF AI OUTPUT
    │    │  _validate_saved_file() again
    │    └─
    │
    ├─ Step 8: _write_sidecar_json() → <output>.report.json
    │
    └─ Returns: output_path
    │
    ▼
enhance.py → report = json.loads(report_path)
    ▼
    Returns dict (printed as JSON to stdout)
```

---

## 2. Concrete Answers to the 10 Audit Questions

### Q1. Di fungsi mana raw tensor/output model pertama kali menjadi image?

**`inference/onnx_sr.py` → `run_onnx_sr()`, baris 268–286**

```python
outputs = session.run(output_names, {input_name: tensor})
result = _to_hwc(np.asarray(outputs[0]), runtime)   # ← 4D tensor → HWC
result = result[:target_h, :target_w, :]              # crop padded
result = np.nan_to_num(result.astype(np.float32))
return np.clip(result, 0.0, 1.0)                      # ← raw AI float32 [0,1]
```

`_to_hwc()` di baris 241 adalah konversi NCHW/NHWC tensor menjadi HWC numpy array float32 [0,1].  
Tidak ada uint8 casting atau PIL Image di tahap ini — still pure numpy.

---

### Q2. Di fungsi mana post-processing diterapkan?

**Tiga lapisan, berurutan dalam `pipeline/pipeline.py`:**

| Order | Fungsi | Dipanggil dari | Kondisi |
|-------|--------|---------------|---------|
| 1 | `_adapt_scale_output()` | `_process_image()`, `_process_image_directml_fast()`, `_process_directml_tiled()` | Jika scale_adapter digunakan |
| 2 | `_apply_directml_postprocess()` | `_process_image_directml_fast()`, `_process_directml_tiled()` per-tile | DirectML path + real enhancer only |
| 3 | `_apply_mode_specific_postprocess()` | Semua path setelah inference | Real AI only (`is_real_enhancer=True`) |
| 4 | `_preserve_portrait_baseline()` | Setelah `_apply_mode_specific_postprocess()` | Preset face_safe=True |

**`_apply_mode_specific_postprocess()`** (baris 719–823) adalah orchestrator utama yang memilih chain berdasarkan `EnhancementMode`. Di dalamnya memanggil `_apply_face_safe_blend()` untuk mode PHOTO dan COMPRESSED_RECOVERY.

---

### Q3. Di fungsi mana face-safe blending diterapkan?

**`pipeline/pipeline.py` → `_apply_face_safe_blend()`, baris 634–717**

Dipanggil dari dalam `_apply_mode_specific_postprocess()` saat:
- `mode == EnhancementMode.PHOTO` AND `post_config is not None`
- `mode == EnhancementMode.COMPRESSED_RECOVERY` AND `post_config is not None`

**Dan** ada satu blending tambahan di `_preserve_portrait_baseline()` (baris 354–368):
```python
blend = np.clip(baseline[:, :, :3] * 0.98 + ai_rgb * 0.02, 0.0, 1.0)
```
Ini aktif untuk preset dengan `face_safe=True` atau `uses_face_safe_postprocess()`.

**Dua mekanisme face-safe yang berbeda:**
1. `_apply_face_safe_blend()` — region-specific masks (skin/eyes/hair), dipanggil dari mode_postprocess
2. `_preserve_portrait_baseline()` — global 98/2 blend, dipanggil setelah mode_postprocess

**Keduanya berjalan berurutan** pada portrait presets, artinya AI output sudah diblend dua kali sebelum keluar dari pipeline.

---

### Q4. Di fungsi mana quality gate membuat keputusan?

**Dua titik keputusan yang berbeda peran:**

**Keputusan 1 (scoring saja) — `app/quality_scorer.py` → `QualityScorer.score()`, baris 614–755**  
Menghasilkan `QualityReport` dengan verdict (`WEAK`, `GOOD`, `STRONG`, dll.).  
**Tidak ada aksi penolakan** — hanya metadata scoring.

**Keputusan 2 (gate sesungguhnya) — `pipeline/exporter.py` → `Exporter._build_final_verdict()`, baris 438–554**  
Menggabungkan:
- `comparison_to_bicubic` (crop_pass_ratio, detail_gain_score, perceptual_quality_score)
- `anti_plastic_face_guard` result dari `_compare_to_bicubic()`
- `fallback_used` flag
- `performance_adapter.used` flag

Menghasilkan final_verdict dict dengan field `verdict` yang menentukan apakah safe_resize_output diaktifkan.

**Keputusan 3 (trigger overwrite) — `Exporter.export()`, baris 99**
```python
if self._should_use_safe_resize_output(meta_for_report["final_verdict"]):
```
Verdicts yang trigger overwrite: `AI_NOT_BETTER_THAN_RESIZE`, `AI_CLEANER_BUT_NOT_SHARPER`, `AI_FACE_TOO_PLASTIC`, `AI_PROCESSED_NOT_BETTER_THAN_RESIZE`, `AI_FAILED_DUE_TO_INTERNAL_DOWNSCALE`.

---

### Q5. Di fungsi mana output AI diganti bicubic atau Lanczos?

**`pipeline/exporter.py` → `Exporter.export()`, baris 99–145**

```python
if self._should_use_safe_resize_output(meta_for_report["final_verdict"]):
    safe_image = self._safe_resize_array(source_path, scale_factor, image)
    safe_pil = self._to_pil(safe_image, config.output_format)
    self._save(safe_pil, output_path, ...)   # ← overwrite file on disk
```

`_safe_resize_array()` (baris 566–578) menggunakan **PIL BICUBIC** (`Image.Resampling.BICUBIC`), bukan Lanczos.

Juga ada Lanczos dalam `_preserve_portrait_baseline()` (inside pipeline):
```python
baseline = _resize_to_shape(source[:, :, :3], result.shape[0], result.shape[1], method="lanczos")
```
Tapi ini bukan fallback — ini bagian dari blending.

---

### Q6. Apakah raw AI output masih dapat diperoleh setelah enhance() selesai?

**Tidak — dalam kondisi normal.** Alasan:

1. `pipeline.process()` mengembalikan array yang sudah dipost-process (bukan raw inference output).
2. `Exporter.export()` menyimpan file terlebih dahulu, lalu **mungkin menimpa** dengan bicubic.
3. Tidak ada mekanisme untuk mengambil hasil intermediate setelah `enhance()` return.
4. Satu-satunya cara mendapatkan raw (pre-post-process) output adalah mengaktifkan `--debug` flag, yang memanggil `app/debug_artifacts.write_debug_artifacts(image, result, debug_dir)` — tapi ini menyimpan `result` (post-processed), bukan raw tensor output.

**Catatan**: `image` dalam `write_debug_artifacts(image, result, ...)` adalah input original, bukan raw AI tensor.

> **⚠ Implikasi reproducibility**: Tidak ada cara mengekstrak raw AI inference output untuk analisis independen tanpa modifikasi kode.

---

### Q7. Apakah output_ai pada benchmark benar-benar raw AI?

**Tidak — benchmark output adalah final export, bukan raw AI.**

Berdasarkan `experiments/scripts/run_benchmark.py`:
```python
report = enhance(args)  # full pipeline including exporter
```

`output_ai/` menyimpan output dari `Exporter.export()`, yang:
1. Sudah melalui semua post-processing
2. **Mungkin sudah ditimpa** dengan bicubic jika verdict gagal
3. Report sidecar JSON berisi `safe_resize_output.used: True` jika overwrite terjadi

**Data dari benchmark_summary.csv** mengkonfirmasi ini:
- `silukman_test_001_portrait`: `sharpness_score_ai == sharpness_score_baseline` → AI output identik dengan baseline (safe_resize overwrite terjadi)
- `silukman_test_003_landscape`: PSNR identik 26.4437 antara AI dan baseline → sama
- `silukman_test_002_night_street`: `AI_BETTER_THAN_BASELINE` → AI benar-benar dipakai

**7 dari 10 sampel** menghasilkan `FALLBACK_USED_OR_BASELINE_COPY` (pixel-identical atau actual fallback).

---

### Q8. Apakah quality gate dapat dimatikan tanpa mengubah behavior production?

**Tidak ada flag resmi untuk disable quality gate.** 

Tapi secara teknis:
- Jika `enforce_saved_validation=False` pada `Exporter.export()` → validasi dimensi tidak raise exception, tapi quality gate tetap berjalan
- Quality gate di `_build_final_verdict()` selalu dipanggil saat `enhancement_meta is not None`
- Benchmark memanggil dengan `enhance(args)` yang selalu set `enforce_saved_validation=True`
- Cara "menonaktifkan" satu-satunya adalah tidak melewatkan `enhancement_meta` ke exporter — tapi ini mengubah behavior

**Dari perspektif CLI**: tidak ada `--no-quality-gate` flag.

> **⚠ Potensi masalah reproducibility**: Tidak ada environment variable atau config switch yang documented untuk bypass quality gate dalam testing/debug mode.

---

### Q9. Apakah fixed model dapat dijalankan tanpa model fallback?

**Ya — dengan `--strict-ai-mode` (default: True).**

Dari `enhance.py` baris 420–421:
```python
parser.add_argument("--strict-ai-mode", dest="strict_ai_mode", action="store_true", default=True)
parser.add_argument("--no-strict-ai-mode", dest="strict_ai_mode", action="store_false")
```

Dengan `strict_ai_mode=True` dan `processing_mode=AI_ENHANCE`:
- `fallback_allowed = not args.strict_ai_mode` → `False`
- Jika model gagal, `AIModelUnavailableError` di-raise, bukan fallback

**Namun ada ambiguitas**: baris 230–233:
```python
fallback_allowed = (
    processing_mode in {ProcessingMode.RESIZE_ONLY, ProcessingMode.PREVIEW}
    or not args.strict_ai_mode
)
```

Dengan default `strict_ai_mode=True` dan mode `AI_ENHANCE`, `fallback_allowed=False`. Tapi `select_model()` memanggil `_find_any_installed_real_model()` sebelum raise error — artinya bisa switch backend tanpa user knowledge.

---

### Q10. Apakah Auto Best benar-benar mengevaluasi banyak model atau hanya rule routing?

**Rule routing — bukan multi-model evaluation.**

Kode di `enhance.py` baris 197–223:
```python
if _is_auto_preset_name(args.preset):
    analysis_result = analyzer.analyze(image)
    resolved_name = choose_preset_for_image(
        analysis_result.image_type,
        None,
        has_faces=analysis_result.has_faces,
    )
    preset = PresetRegistry().get(resolved_name)
```

`choose_preset_for_image()` di `app/core/routing.py` adalah **lookup table statis** (baris 31–55). Tidak ada inferensi multiple models, tidak ada score comparison antara candidates.

Report field `auto_best.tested_presets` di baris 369:
```python
"tested_presets": ["Portrait Natural", "Portrait HD", "Photo Detail"] if analysis_result.has_faces else [preset.name],
```
Ini adalah **hardcoded list** — bukan hasil evaluasi aktual. Hanya satu model yang dijalankan.

> **⚠ Discrepancy dengan dokumentasi**: README dan preprint menyebut "Auto Best evaluates multiple candidates" tapi implementasi hanya menjalankan satu preset berdasarkan rule routing.

---

## 3. Artifact Inventory Per Tahap

| Tahap | File/Object | Format | Persistent? |
|-------|-------------|--------|-------------|
| Input read | `image` (numpy) | float32 HWC [0,1] | In-memory only |
| Analysis | `analysis_result` | AnalysisResult dataclass | In-memory only |
| Model selection | `(model_path, backend_type, config)` | tuple + dict | In-memory only |
| Raw inference | `result` dari `run_onnx_sr()` | float32 HWC [0,1] | In-memory, lost after post-process |
| Post-processed | `result` dari `pipeline.process()` | float32 HWC [0,1] | In-memory only |
| QualityReport | `quality_report` | QualityReport dataclass | In-memory only |
| First write | `{output}.png/jpg/webp` | JPEG/PNG/WEBP | Disk (may be overwritten) |
| Comparison | `comparison/` directory | JPEG images | Disk, permanent |
| Safe resize | `{output}.png/jpg/webp` | JPEG/PNG/WEBP | Disk (overwrites first write) |
| Sidecar JSON | `{output}.report.json` | JSON | Disk, permanent |
| Debug artifacts | `debug/` directory | PNG/NPY | Disk, only if --debug flag |
| Benchmark report | `experiments/reports/*.json` | JSON | Disk |
| Benchmark CSV | `experiments/benchmark_summary.csv` | CSV | Disk |

---

## 4. Titik Overwrite (Overwrite Points)

### Overwrite 1 — `_preserve_portrait_baseline()` di pipeline (in-memory)
- **File**: `pipeline/pipeline.py`, baris 354–368
- **Trigger**: `preset.face_safe=True` atau `_uses_face_safe_postprocess()`
- **Effect**: AI output digantikan 98% oleh Lanczos baseline sebelum keluar dari pipeline
- **Tidak ada logging** bahwa overwrite terjadi di sini

### Overwrite 2 — `Exporter._safe_resize_array()` (on-disk)
- **File**: `pipeline/exporter.py`, baris 99–145
- **Trigger**: verdict ∈ {AI_NOT_BETTER_THAN_RESIZE, AI_FACE_TOO_PLASTIC, AI_CLEANER_BUT_NOT_SHARPER, ...}
- **Effect**: File di disk ditimpa dengan bicubic resize dari source original
- **Dicatat** di sidecar JSON sebagai `safe_resize_output.used: True`

### Overwrite 3 — Benchmark report overwrite (on-disk)
- **File**: `experiments/scripts/run_benchmark.py`, baris 423
- **Trigger**: Setiap kali `run_single_benchmark()` dijalankan
- **Effect**: `experiments/reports/{sample_id}_report.json` ditimpa tanpa warning

---

## 5. Potensi Data Leakage

### 5.1 Path Leakage ke JSON Reports
- `pipeline/exporter.py` baris 328–352: Fungsi `make_paths_relative()` berusaha menghapus absolute path tapi ada hardcoded fallback list:
  ```python
  for p in ["D:\\BELAJAR\\image_enhancer\\silukman_image_enhancer\\", ...]:
  ```
  Ini **hardcoded path developer** — akan gagal di mesin lain dan bisa meninggalkan absolute path dalam JSON.

### 5.2 Model Path di Logs
- `app/model_resolver.py` baris 646: `logger.info("[MODEL] Full path: %s", model_path)` — jika logging diarahkan ke file atau UI, model path absolut terekspos.

### 5.3 Debug Artifacts Tanpa Sanitasi
- `app/debug_artifacts.write_debug_artifacts()` menulis PNG ke `debug/` directory. Tidak ada pembersihan otomatis. Jika accidentally di-commit, bisa mengekspos sample data.

### 5.4 EXIF Preservation
- `Exporter._read_exif()` membaca dan menulis ulang EXIF dari source file. Jika source mengandung GPS coordinates atau identitas, EXIF ikut tersimpan di output.

---

## 6. Potensi Circular Evaluation

### 6.1 Circular dalam `_compare_to_bicubic()`
`Exporter._compare_to_bicubic(source_path, enhanced)` (baris 634) membuka `source_path` dan membuat baseline bicubic **dari source original**. Namun nilai `enhanced` yang dibandingkan sudah melalui `_preserve_portrait_baseline()` yang sudah blended dengan Lanczos baseline dari source yang sama.

**Masalah**: Untuk portrait presets, `enhanced` sudah mengandung 98% dari Lanczos baseline. Ketika dibandingkan dengan bicubic baseline baru yang dibuat dari source yang sama, hasil perbandingan cenderung menunjukkan **kesamaan tinggi bukan karena AI bagus, tapi karena AI output sudah diblend dengan baseline**.

Ini menjelaskan mengapa 7/10 benchmark samples menghasilkan `FALLBACK_USED_OR_BASELINE_COPY`.

### 6.2 Recursive Call dalam Fast Preset Path
`Pipeline._resize_for_fast_preset()` (baris 382–428) memanggil `self.process()` secara rekursif dengan flag `_fast_resize_active=True`. Jika `_fast_resize_active` tidak di-reset dengan benar (ada `try/finally` tapi), infinite recursion bisa terjadi dalam edge cases.

### 6.3 Double Face-Safe Processing
Untuk portrait presets dengan `post_processing_config`:
1. `_apply_face_safe_blend()` dipanggil dari `_apply_mode_specific_postprocess()`
2. `_preserve_portrait_baseline()` dipanggil setelah mode_postprocess

Keduanya mengakses Haar cascade detection secara independent. Tidak ada shared state — berarti face detection bisa dijalankan **dua kali** pada image yang sama dalam satu pipeline run.

---

## 7. Masalah Reproducibility

### 7.1 `output_ai` Bukan Raw AI
Benchmark melabeli direktori sebagai `output_ai/` tapi isinya mungkin adalah bicubic resize. Tidak ada direktori terpisah untuk raw AI vs. final export.

### 7.2 SSIM Tidak Tersedia
Semua 10 baris benchmark_summary.csv memiliki `ssim_baseline: NOT_AVAILABLE` dan `ssim_ai: NOT_AVAILABLE`. `scikit-image` tidak terinstal di environment ini. SSIM tidak dapat direproduksi tanpa instalasi tambahan.

### 7.3 Preset Routing Tidak Deterministik untuk "Auto"
`auto_best.tested_presets` diisi berdasarkan `has_faces` boolean, bukan hasil evaluasi aktual. Nilai ini bisa berbeda jika Haar cascade memberikan hasil berbeda pada run berbeda.

### 7.4 Non-Reproducible Benchmark Metrics
Benchmark menggunakan `time.perf_counter()` untuk `runtime_ms` yang platform-dependent. Tidak ada seed untuk randomness dalam sampling.

### 7.5 Hardcoded Path di Exporter
`pipeline/exporter.py` baris 339–342 berisi hardcoded developer paths:
```python
for p in ["D:\\BELAJAR\\image_enhancer\\silukman_image_enhancer\\", "d:\\BELAJAR\\..."]
```
Di mesin lain, path ini tidak akan cocok dan sidecar JSON akan mengandung absolute paths lengkap.

### 7.6 Benchmark Reports Overwrite Tanpa Versioning
Setiap `run_benchmark.py` menimpa semua JSON reports tanpa menyimpan run sebelumnya.

---

## 8. Unit Test Results

**Command dijalankan**:
```powershell
python -m pytest tests/unit -v --tb=short
```

**Hasil**:

| Metric | Nilai |
|--------|-------|
| **Total tests** | **516** |
| Passed | **516** ✅ |
| Failed | 0 |
| Error | 0 |
| Skipped | 0 |
| Duration | 28.17 detik |

**Distribusi test files** (28 files, 516 tests):

| Test File | Coverage Area |
|-----------|--------------|
| `test_quality_verdict_threshold.py` | Verdict gating threshold logic |
| `test_verdict_delta_metrics.py` | Delta metric prioritization |
| `test_quality_scorer_gating.py` | QualityScorer score calculations |
| `test_tile_manager.py` | TileManager split/merge/memory |
| `test_model_resolver.py` | Model selection & fallback logic |
| `test_exporter.py` | Exporter, quality gate, overwrite |
| `test_pipeline_fast_path.py` | Fast preset internal resize |
| `test_portrait_model_routing.py` | Portrait-safe preset routing |
| `test_portrait_quality_guard.py` | Anti-plastic face guard |
| `test_final_verdict.py` | Final verdict decision logic |
| `test_preset_registry.py` | Preset definitions & registry |
| `test_preset_compatibility.py` | Preset-content compatibility |
| + 16 lainnya | Various helpers & tools |

**Catatan penting**: Semua 516 test berhasil karena mereka **menggunakan mock backends** — tidak ada test yang menjalankan inference model asli. Test coverage mencakup logic tapi tidak mencakup end-to-end GPU inference path.

---

## 9. Daftar Perubahan Prioritas

### 🔴 Prioritas Tinggi (reproducibility/correctness)

| # | Masalah | File | Rekomendasi |
|---|---------|------|-------------|
| P1 | `output_ai/` berisi final export (mungkin bicubic), bukan raw AI | `run_benchmark.py` | Buat direktori `output_ai_raw/` sebelum overwrite, atau catat `safe_resize_output` per-sample |
| P2 | `auto_best.tested_presets` hardcoded, bukan evaluasi aktual | `enhance.py` L369 | Hapus atau rename ke `routing_candidates` agar tidak misleading |
| P3 | Portrait AI contribution hanya 2% karena `_preserve_portrait_baseline()` | `pipeline.py` L365 | Dokumentasikan eksplisit atau ubah blend ratio menjadi configurable |
| P4 | Hardcoded developer paths di exporter | `exporter.py` L339-342 | Ganti dengan `PROJECT_ROOT` dynamis atau hapus fallback list |

### 🟡 Prioritas Sedang (quality/observability)

| # | Masalah | File | Rekomendasi |
|---|---------|------|-------------|
| P5 | Double face detection (2 Haar cascade runs) per pipeline run | `pipeline.py` | Cache face detection result antara `_apply_face_safe_blend()` dan `_preserve_portrait_baseline()` |
| P6 | Raw AI tensor tidak accessible setelah enhance() selesai | `enhance.py`, `pipeline.py` | Tambah optional intermediate artifact save di --debug mode |
| P7 | Quality gate tidak bisa di-bypass untuk testing | `exporter.py` | Tambah `--skip-quality-gate` flag di CLI |
| P8 | SSIM selalu `NOT_AVAILABLE` di benchmark | `run_benchmark.py` | Tambah `scikit-image` ke `requirements-dev.txt` atau implementasi SSIM manual |

### 🟢 Prioritas Rendah (documentation/hygiene)

| # | Masalah | File | Rekomendasi |
|---|---------|------|-------------|
| P9 | Benchmark reports ditimpa tanpa versioning | `run_benchmark.py` | Tambah timestamp atau run-id ke output directories |
| P10 | `_preserve_portrait_baseline()` tidak menghasilkan log entry | `pipeline.py` | Tambah logger.info() saat portrait blend diaktifkan |
| P11 | EXIF preservation bisa meloloskan GPS metadata | `exporter.py` | Tambah option `--strip-exif` ke CLI |
| P12 | Preprint Section 6.1 mengklaim `+84.8% texture gain` tanpa referensi ke benchmark tertentu | `paper/preprint.md` | Tambah referensi ke specific experiment report |

---

## 10. Ringkasan Eksekutif

Pipeline Silukman Image Enhancer adalah sistem yang solid secara arsitektur dengan beberapa temuan penting:

**Yang Bekerja Dengan Baik**:
- Quality gate di `Exporter._build_final_verdict()` benar-benar memproteksi output dari artefak
- `_preserve_portrait_baseline()` efektif mencegah plastic face dengan blend 98/2
- Strict AI mode mencegah silent fallback ke resize

**Yang Perlu Perhatian**:
1. **Benchmark `output_ai/` tidak reliable sebagai "AI output"** — 7/10 sampel adalah bicubic karena quality gate atau portrait blending (yang sudah 98% baseline)
2. **Auto Best bukan multi-model evaluation** — hanya rule routing, label "Auto Best" menyesatkan
3. **Circular evaluation** pada portrait presets: output sudah diblend dengan baseline sebelum dibandingkan dengan baseline baru
4. **Hardcoded paths** mengurangi portability cross-machine
