# Preset Mode Routing Fix — Bugfix Design

## Overview

Bug ini terjadi ketika foto nyata (portrait/group_photo) diproses menggunakan `enhancement_mode: anime` padahal preset "High Quality" dipilih — yang seharusnya menggunakan `enhancement_mode: photo`. Akibatnya AI berjalan dengan mode yang salah dan menghasilkan output lebih buruk dari bicubic resize: `detail_gain_score: -24.83`, `edge_detail_delta: -22.51`, `face_naturalness_score: 6.30` (di bawah threshold 7.5), `skin_texture_loss_score: 6.62` (di atas threshold 5.5), `crop_pass_ratio: 0.125`.

Strategi perbaikan bersifat **layered defense**:
1. Deteksi tipe gambar sebelum routing (`ImageTypeDetector`)
2. Resolusi mode berdasarkan tipe gambar (`EnhancementModeResolver`)
3. Aturan kompatibilitas preset-mode (`preset_compatibility.json` + `PresetValidator`)
4. Anti-plastic face guard di `QualityScorer`
5. Verdict baru untuk kondisi mode salah
6. Auto-koreksi mode secara default
7. Report lengkap dengan field override

---

## Glossary

- **Bug_Condition (C)**: Kondisi yang memicu bug — ketika preset "High Quality" digunakan pada foto nyata tetapi `enhancement_mode: anime` dipilih alih-alih `enhancement_mode: photo`
- **Property (P)**: Perilaku yang diinginkan — sistem SHALL mendeteksi tipe gambar dan memilih mode yang kompatibel sebelum memproses
- **Preservation**: Perilaku existing yang tidak boleh berubah — gambar anime tetap menggunakan `enhancement_mode: anime`, preset lain tetap berjalan sesuai konfigurasi
- **ImageTypeDetector**: Modul baru di `app/core/image_type_detector.py` yang mendeteksi tipe gambar input dan mengembalikan metadata lengkap
- **EnhancementModeResolver**: Modul baru di `app/core/enhancement_mode_resolver.py` yang menentukan mode yang tepat berdasarkan tipe gambar dan preset
- **PresetValidator**: Modul baru di `app/core/preset_validator.py` yang memvalidasi kompatibilitas preset dengan tipe gambar dan mode
- **Anti-Plastic Face Guard**: Guard di `QualityScorer` yang memblokir output jika `skin_texture_loss > 5.5` atau `face_naturalness < 7.5`
- **mode_override_applied**: Flag di report yang menandakan bahwa mode telah dikoreksi secara otomatis
- **real_photo_types**: Set tipe gambar yang diklasifikasikan sebagai foto nyata: `portrait`, `selfie`, `group_photo`, `real_photo`, `general_photo`, `landscape`, `object`, `product`, `building`, `texture`
- **anime_types**: Set tipe gambar yang diklasifikasikan sebagai anime/ilustrasi: `anime`, `cartoon`, `illustration`, `digital_art`

---

## Bug Details

### Bug Condition

Bug termanifestasi ketika preset "High Quality" digunakan pada foto nyata (portrait/group_photo) dan sistem memilih `enhancement_mode: anime` karena tidak ada mekanisme deteksi tipe gambar sebelum routing mode. Sistem tidak memiliki aturan kompatibilitas yang memblokir `anime` mode untuk foto nyata, tidak ada resolver yang memetakan tipe gambar ke mode yang tepat, dan tidak ada guard yang menolak output berkualitas buruk akibat mode yang salah.

**Formal Specification:**
```
FUNCTION isBugCondition(input)
  INPUT: input of type EnhancementRequest
  OUTPUT: boolean

  RETURN input.preset_name == "High Quality"
         AND input.image_type IN real_photo_types
         AND input.enhancement_mode == EnhancementMode.ANIME
         AND NOT modeResolverExists()
         AND NOT presetCompatibilityRuleExists(input.preset_name, input.image_type)
END FUNCTION
```

### Examples

- **Contoh 1**: Input foto portrait, preset "High Quality", mode dipilih `anime`
  - Expected: sistem mendeteksi `image_type: portrait`, resolver memilih `enhancement_mode: photo`, output memiliki `face_naturalness >= 7.5`
  - Actual: `enhancement_mode: anime` digunakan, output memiliki `face_naturalness: 6.30`, `skin_texture_loss: 6.62`, `detail_gain_score: -24.83`

- **Contoh 2**: Input foto group_photo, preset "High Quality", mode dipilih `anime`
  - Expected: resolver mendeteksi `group_photo` sebagai real photo type, override ke `enhancement_mode: photo`, report mencatat `mode_override_applied: true`
  - Actual: mode tidak dikoreksi, AI berjalan dengan mode anime pada foto nyata, output lebih buruk dari bicubic resize

- **Contoh 3**: Input gambar anime, preset "Anime Clean", mode `anime`
  - Expected: tidak ada perubahan — mode `anime` tetap digunakan, tidak ada override
  - Actual (setelah fix): perilaku tetap sama, tidak ada regresi

- **Edge Case**: Input foto nyata, preset "High Quality", `auto_correct_invalid_mode: false` (strict mode)
  - Expected: sistem mengembalikan error `AI_WRONG_MODE_FOR_PHOTO` tanpa memproses
  - Actual (setelah fix): verdict `AI_WRONG_MODE_FOR_PHOTO` dikembalikan, processing dihentikan

---

## Expected Behavior

### Preservation Requirements

**Unchanged Behaviors:**
- Gambar anime, cartoon, atau illustration HARUS TETAP menggunakan `enhancement_mode: anime` tanpa override
- Preset selain "High Quality" yang sudah dikonfigurasi dengan benar HARUS TETAP berjalan sesuai konfigurasi tanpa perubahan
- `enhancement_mode: photo` yang sudah dipilih secara eksplisit dan benar untuk foto nyata HARUS TETAP diproses tanpa override
- Resize-only mode HARUS TETAP menghasilkan output resize biasa tanpa pengaruh dari routing logic baru
- EXIF metadata preservation HARUS TETAP berjalan ketika diaktifkan
- Tiling untuk gambar besar HARUS TETAP memproses dalam tiles dengan overlap dan blending yang benar
- Backend `onnx_directml` HARUS TETAP menggunakan `DmlExecutionProvider` untuk inference
- Output format PNG HARUS TETAP menggunakan lossless compression
- Output format JPG HARUS TETAP menggunakan quality setting yang dikonfigurasi

**Scope:**
Semua input yang TIDAK melibatkan kondisi bug (preset "High Quality" + foto nyata + mode anime) harus sepenuhnya tidak terpengaruh oleh fix ini. Ini mencakup:
- Semua preset selain "High Quality" yang sudah berjalan dengan benar
- Gambar anime yang diproses dengan mode anime
- Foto nyata yang sudah menggunakan mode photo dengan benar
- Semua operasi non-AI (resize, denoise, artifact reduction)

---

## Hypothesized Root Cause

Berdasarkan analisis bug dan kode yang ada, penyebab paling mungkin adalah:

1. **Tidak Ada Image Type Detection Sebelum Routing**: Sistem tidak mendeteksi tipe gambar input sebelum menentukan `enhancement_mode`. `Analyzer._classify_image_type()` sudah ada tetapi hasilnya tidak digunakan untuk memvalidasi atau mengoreksi mode yang dipilih preset.
   - Lokasi: `app/analyzer.py`, `app/preset_registry.py`
   - Evidence: `AnalysisResult.image_type` dikembalikan tetapi tidak ada mekanisme yang menggunakannya untuk memblokir mode yang tidak kompatibel

2. **Tidak Ada Preset Compatibility Rules untuk Mode**: `app/config/preset_compatibility.json` sudah ada dan memblokir preset tertentu untuk tipe gambar tertentu, tetapi tidak memiliki aturan yang memblokir `enhancement_mode: anime` untuk preset "High Quality" pada foto nyata.
   - Lokasi: `app/config/preset_compatibility.json`, `app/preset_compatibility.py`
   - Evidence: "High Quality" hanya memiliki `blocked_image_types: ["anime"]` — ini memblokir preset untuk gambar anime, bukan sebaliknya (mode anime untuk foto nyata)

3. **Tidak Ada Enhancement Mode Resolver**: Tidak ada komponen yang secara eksplisit memetakan `(preset_name, image_type)` → `enhancement_mode` yang tepat. Mode saat ini hanya diambil langsung dari definisi preset tanpa mempertimbangkan tipe gambar aktual.
   - Lokasi: Tidak ada file resolver yang relevan
   - Evidence: `Preset.enhancement_mode` di-set statis di `preset_registry.py` tanpa logika runtime berdasarkan tipe gambar

4. **Tidak Ada Anti-Plastic Face Guard**: `QualityScorer` tidak memiliki guard yang memblokir output ketika `skin_texture_loss > 5.5` atau `face_naturalness < 7.5`. Verdict `AI_WRONG_MODE_FOR_PHOTO` dan `AI_FACE_TOO_PLASTIC` belum ada.
   - Lokasi: `app/quality_scorer.py`, `_assign_gated_verdict()`
   - Evidence: Tidak ada pengecekan `skin_texture_loss_score` atau `face_naturalness_score` di verdict logic yang ada

5. **Verdict Tidak Mencerminkan Kondisi Mode Salah**: Verdict yang ada (`completed_ai_not_better_than_resize`) tidak secara eksplisit mengidentifikasi bahwa penyebabnya adalah mode yang salah. Ini menyulitkan debugging dan auto-correction.
   - Lokasi: `app/quality_scorer.py`, `_VERDICT_RANK`
   - Evidence: Tidak ada `AI_WRONG_MODE_FOR_PHOTO` di `_VERDICT_RANK`

6. **Tidak Ada Auto-Correction untuk Mode yang Salah**: Sistem tidak memiliki mekanisme untuk secara otomatis mengoreksi mode yang tidak kompatibel sebelum memproses.
   - Lokasi: Tidak ada komponen auto-correction
   - Evidence: Tidak ada `auto_correct_invalid_mode` flag atau resolver yang dipanggil sebelum pipeline berjalan

7. **Report Tidak Menyertakan Field Override**: Report yang dihasilkan tidak menyertakan `detected_image_type`, `requested_enhancement_mode`, `resolved_enhancement_mode`, `mode_override_applied`, dan `mode_override_reason` — sehingga sulit untuk mendiagnosis masalah routing.
   - Lokasi: `pipeline/exporter.py`, sidecar JSON generation
   - Evidence: Field-field tersebut tidak ada di `QualityReport` atau sidecar JSON

---

## Correctness Properties

Property 1: Bug Condition — Real Photo Gets Photo Mode

_For any_ enhancement request where `preset_name == "High Quality"` AND `image_type IN real_photo_types` (portrait, selfie, group_photo, real_photo, general_photo), the fixed system SHALL resolve `enhancement_mode` to `"photo"` — NEVER `"anime"` — before passing the request to the AI pipeline.

**Validates: Requirements 2.1, 2.4, 2.5, 2.8**

Property 2: Preservation — Anime Images Keep Anime Mode

_For any_ enhancement request where `image_type IN anime_types` (anime, cartoon, illustration, digital_art), the fixed system SHALL preserve `enhancement_mode: anime` without any override, producing the same output as the original system.

**Validates: Requirements 3.1, 3.2, 3.3**

---

## Fix Implementation

### Changes Required

Dengan asumsi root cause analysis di atas benar, perubahan berikut diperlukan:

---

**File**: `app/core/image_type_detector.py` *(baru)*

**Fungsi**: `ImageTypeDetector.detect()`

**Perubahan Spesifik**:
1. **Buat modul baru** yang mendeteksi tipe gambar dan mengembalikan metadata lengkap
   - Return dataclass `ImageTypeResult` dengan field: `image_type`, `is_real_photo`, `has_face`, `has_text`, `is_anime`, `is_document`, `confidence`
   - `image_type` menggunakan taxonomy yang konsisten dengan `preset_compatibility.py`: `portrait`, `selfie`, `group_photo`, `general_photo`, `anime`, `cartoon`, `illustration`, `text`, `document`, `screenshot`, `logo`, `landscape`, `object`, `product`, `building`, `texture`
   - Reuse logika dari `Analyzer._classify_image_type()` dan `FaceDetector` yang sudah ada
   - Tambahkan confidence score (0.0–1.0) untuk setiap klasifikasi

---

**File**: `app/core/enhancement_mode_resolver.py` *(baru)*

**Fungsi**: `EnhancementModeResolver.resolve()`

**Perubahan Spesifik**:
2. **Buat modul baru** yang memetakan `(image_type, preset_name)` → `EnhancementMode` yang tepat
   - Hard rule: `if preset == "High Quality" AND image_type IN real_photo_types → enhancement_mode = "photo"` (NEVER anime)
   - Mapping umum: `real_photo_types → "photo"`, `anime_types → "anime"`, `text_types → "text_ui"`
   - Return `ModeResolutionResult` dengan field: `resolved_mode`, `override_applied`, `override_reason`, `original_mode`
   - Konfigurasi: `auto_correct_invalid_mode: bool = True`, `strict_mode: bool = False`
   - Jika `strict_mode = True` dan mode tidak kompatibel: raise `IncompatibleModeError` alih-alih auto-correct

---

**File**: `app/config/preset_compatibility.json` *(modifikasi)*

**Perubahan Spesifik**:
3. **Tambahkan aturan mode compatibility** untuk preset "High Quality" dan preset lain yang relevan
   - Tambahkan field `blocked_enhancement_modes` per preset
   - "High Quality": `blocked_enhancement_modes: ["anime"]` untuk `real_photo_types`
   - Tambahkan `portrait` dan `group_photo` ke `allowed_image_types` untuk "High Quality" (saat ini hanya `object`, `building`, dll.)

---

**File**: `app/core/preset_validator.py` *(baru)*

**Fungsi**: `PresetValidator.validate()`

**Perubahan Spesifik**:
4. **Buat modul baru** yang memvalidasi kombinasi `(preset, image_type, enhancement_mode)`
   - Gunakan `preset_compatibility.json` sebagai sumber aturan
   - Integrasikan dengan `EnhancementModeResolver` untuk auto-correction
   - Return `ValidationResult` dengan field: `is_valid`, `corrected_mode`, `warnings`, `errors`
   - Jika `auto_correct_invalid_mode = True`: koreksi mode dan catat di `warnings`
   - Jika `strict_mode = True`: kembalikan error tanpa koreksi

---

**File**: `app/quality_scorer.py` *(modifikasi)*

**Fungsi**: `_assign_gated_verdict()`, `QualityScorer.score()`

**Perubahan Spesifik**:
5. **Tambahkan Anti-Plastic Face Guard**:
   - Tambahkan parameter `skin_texture_loss: float | None = None` dan `face_naturalness: float | None = None` ke `_assign_gated_verdict()`
   - Guard: `if skin_texture_loss > 5.5 → verdict = "AI_FACE_TOO_PLASTIC"` (blokir output)
   - Guard: `if face_naturalness < 7.5 → verdict = "AI_FACE_TOO_PLASTIC"` (blokir output)
   - Guard: `if wrong_mode_detected → verdict = "AI_WRONG_MODE_FOR_PHOTO"`

6. **Tambahkan Verdict Baru** ke `_VERDICT_RANK`:
   - `"AI_WRONG_MODE_FOR_PHOTO"`: rank -3 (lebih buruk dari FAILED)
   - `"AI_FACE_TOO_PLASTIC"`: rank -2 (setara FAILED)
   - `"AI_PROCESSED_CLEANER_BUT_NOT_SHARPER"`: rank 0 (setara WEAK)
   - `"AI_PROCESSED_NOT_BETTER_THAN_RESIZE"`: rank -1 (setara UPSCALE_ONLY)
   - `"AI_ENHANCED_MODERATE"`: rank 1 (setara MODERATE)
   - `"AI_ENHANCED_STRONG"`: rank 3 (setara STRONG)

7. **Tambahkan field baru ke `QualityReport`** di `app/models.py`:
   - `skin_texture_loss: Optional[float] = None`
   - `face_naturalness: Optional[float] = None`
   - `wrong_mode_detected: Optional[bool] = None`

---

**File**: `tests/test_preset_mode_routing.py` *(baru)*

**Perubahan Spesifik**:
8. **Buat test suite baru** yang mencakup semua skenario routing
   - Unit tests untuk `ImageTypeDetector`, `EnhancementModeResolver`, `PresetValidator`
   - Property-based tests menggunakan Hypothesis untuk preservation checking
   - Integration tests untuk full routing flow

---

## Testing Strategy

### Validation Approach

Strategi testing mengikuti dua fase: pertama, surface counterexample yang mendemonstrasikan bug pada kode yang belum diperbaiki (exploratory), kemudian verifikasi bahwa fix bekerja dengan benar dan tidak merusak perilaku existing (preservation).

### Exploratory Bug Condition Checking

**Goal**: Surface counterexample yang mendemonstrasikan bug SEBELUM implementasi fix. Konfirmasi atau refutasi root cause analysis. Jika refutasi, perlu re-hypothesize.

**Test Plan**: Tulis test yang mensimulasikan request enhancement dengan preset "High Quality" pada foto nyata dan assert bahwa `enhancement_mode` yang digunakan adalah `photo`, bukan `anime`. Jalankan test ini pada kode yang BELUM diperbaiki untuk mengobservasi kegagalan.

**Test Cases**:
1. **Portrait + High Quality Test**: Buat request dengan `image_type: portrait`, preset "High Quality", assert `resolved_enhancement_mode == "photo"` (akan gagal pada kode unfixed karena tidak ada resolver)
2. **Group Photo + High Quality Test**: Buat request dengan `image_type: group_photo`, preset "High Quality", assert mode bukan `anime` (akan gagal pada kode unfixed)
3. **Anti-Plastic Guard Test**: Buat `QualityReport` dengan `face_naturalness: 6.30` dan `skin_texture_loss: 6.62`, assert verdict adalah `AI_FACE_TOO_PLASTIC` (akan gagal karena verdict belum ada)
4. **Report Fields Test**: Jalankan enhancement dan assert report menyertakan `detected_image_type`, `mode_override_applied` (akan gagal karena field belum ada)

**Expected Counterexamples**:
- `enhancement_mode` tetap `anime` untuk foto portrait dengan preset "High Quality"
- Tidak ada `AI_WRONG_MODE_FOR_PHOTO` atau `AI_FACE_TOO_PLASTIC` di verdict
- Report tidak memiliki field `detected_image_type` atau `mode_override_applied`

### Fix Checking

**Goal**: Verifikasi bahwa untuk semua input di mana bug condition berlaku, sistem yang sudah diperbaiki menghasilkan perilaku yang benar.

**Pseudocode:**
```
FOR ALL input WHERE isBugCondition(input) DO
  result := resolveMode_fixed(input)
  ASSERT result.resolved_enhancement_mode == "photo"
  ASSERT result.mode_override_applied == True
  ASSERT result.mode_override_reason IS NOT NULL
  ASSERT result.detected_image_type IN real_photo_types
END FOR

FOR ALL output WHERE isBugCondition(output.request) DO
  quality := scoreQuality_fixed(output)
  ASSERT quality.face_naturalness >= 7.5
  ASSERT quality.skin_texture_loss <= 5.5
  ASSERT quality.verdict NOT IN ["AI_WRONG_MODE_FOR_PHOTO", "AI_FACE_TOO_PLASTIC"]
END FOR
```

### Preservation Checking

**Goal**: Verifikasi bahwa untuk semua input di mana bug condition TIDAK berlaku, sistem yang sudah diperbaiki menghasilkan hasil yang sama dengan sistem original.

**Pseudocode:**
```
FOR ALL input WHERE NOT isBugCondition(input) DO
  ASSERT resolveMode_original(input) == resolveMode_fixed(input)
END FOR

FOR ALL input WHERE image_type IN anime_types DO
  ASSERT resolveMode_fixed(input).resolved_enhancement_mode == "anime"
  ASSERT resolveMode_fixed(input).mode_override_applied == False
END FOR
```

**Testing Approach**: Property-based testing direkomendasikan untuk preservation checking karena:
- Menghasilkan banyak test case secara otomatis di seluruh input domain
- Menangkap edge case yang mungkin terlewat oleh unit test manual
- Memberikan jaminan kuat bahwa perilaku tidak berubah untuk semua input non-buggy

**Test Plan**: Observasi perilaku pada kode unfixed untuk gambar anime dan preset yang sudah benar, kemudian tulis property-based test yang menangkap perilaku tersebut.

**Test Cases**:
1. **Anime Preservation**: Verifikasi bahwa gambar anime dengan preset "Anime Clean" tetap menggunakan `enhancement_mode: anime` setelah fix
2. **Correct Photo Mode Preservation**: Verifikasi bahwa foto nyata yang sudah menggunakan `enhancement_mode: photo` tidak diubah
3. **Other Preset Preservation**: Verifikasi bahwa preset selain "High Quality" tidak terpengaruh oleh routing logic baru
4. **Resize-Only Preservation**: Verifikasi bahwa resize-only mode tidak terpengaruh oleh perubahan routing

### Unit Tests

- Test `ImageTypeDetector.detect()` dengan berbagai tipe gambar (portrait, anime, text, landscape)
- Test `EnhancementModeResolver.resolve()` dengan semua kombinasi `(preset_name, image_type)` yang relevan
- Test hard rule: `High Quality + portrait → photo mode` (NEVER anime)
- Test `PresetValidator.validate()` dengan mode yang kompatibel dan tidak kompatibel
- Test anti-plastic face guard: `face_naturalness < 7.5 → AI_FACE_TOO_PLASTIC`
- Test anti-plastic face guard: `skin_texture_loss > 5.5 → AI_FACE_TOO_PLASTIC`
- Test verdict baru: `AI_WRONG_MODE_FOR_PHOTO`, `AI_FACE_TOO_PLASTIC`, `AI_ENHANCED_MODERATE`, `AI_ENHANCED_STRONG`
- Test report fields: `detected_image_type`, `mode_override_applied`, `mode_override_reason`

### Property-Based Tests

- Generate random `(preset_name, image_type)` pairs dan verifikasi bahwa `real_photo_types` TIDAK PERNAH mendapatkan `enhancement_mode: anime` dari preset "High Quality"
- Generate random gambar anime dan verifikasi bahwa mode `anime` selalu dipertahankan (tidak pernah di-override ke `photo`)
- Generate random `face_naturalness` values di bawah 7.5 dan verifikasi bahwa verdict selalu `AI_FACE_TOO_PLASTIC`
- Generate random `skin_texture_loss` values di atas 5.5 dan verifikasi bahwa verdict selalu `AI_FACE_TOO_PLASTIC`
- Generate random preset + image_type combinations dan verifikasi bahwa resolver selalu menghasilkan mode yang konsisten (deterministic)

### Integration Tests

- Test full routing flow: input foto portrait → `ImageTypeDetector` → `EnhancementModeResolver` → preset "High Quality" dengan `enhancement_mode: photo`
- Test auto-correction flow: request dengan mode yang salah → `PresetValidator` mengoreksi → report mencatat `mode_override_applied: true`
- Test strict mode flow: `strict_mode = True` + mode yang salah → `IncompatibleModeError` dikembalikan tanpa processing
- Test report completeness: verifikasi semua field baru ada di output report (`detected_image_type`, `requested_enhancement_mode`, `resolved_enhancement_mode`, `mode_override_applied`, `mode_override_reason`)
- Test preservation: gambar anime dengan preset "Anime Clean" menghasilkan output yang identik sebelum dan sesudah fix
