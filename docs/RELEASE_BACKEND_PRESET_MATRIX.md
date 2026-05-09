# Release Backend-Preset Matrix

Dokumen ini merangkum hasil verifikasi publish untuk kombinasi backend dan preset.
Matrix dijalankan satu per satu memakai runner `tools/backend_preset_matrix_test.py`.

## Test Scope

- Input: `samples\IMG-20250403-WA0062.jpg`
- Working input: `scratch_publish_matrix\IMG-20250403-WA0062_ab_preview.jpg`
- Scale: `2x`
- Strict AI mode: `true`
- Output detail JSON: `scratch_publish_matrix\backend_preset_matrix_report.json`

Command:

```powershell
python tools\backend_preset_matrix_test.py samples\IMG-20250403-WA0062.jpg --output-dir scratch_publish_matrix --max-input-side 128 --scale 2
```

## Status Legend

- `PASS`: kombinasi berhasil, tidak memakai resize fallback, dan lolos publishability checks.
- `INCOMPATIBLE`: preset guard menolak tipe gambar ini. Ini expected untuk preset khusus text, anime, portrait, atau product pada sample `general_photo`.
- `SKIP`: backend terdaftar, tetapi tidak bisa dipakai sebagai pilihan rilis saat ini.
- `FAIL`: crash atau gagal validasi.
- `FALLBACK`: selesai lewat resize/model fallback dan harus direview sebelum publish.
- `WEAK`: selesai, tetapi final verdict belum publishable atau tidak lebih baik dari resize.

## Backend Labels

| Label | Backend | Release UI Status | Reason |
| --- | --- | --- | --- |
| A | `opencv_sr` | Enabled | PASS pada kombinasi kompatibel. |
| B | `onnx_cpu` | Enabled | PASS pada kombinasi kompatibel. |
| C | `onnx_directml` | Enabled | PASS pada kombinasi kompatibel. |
| D | `pytorch_cuda` | Disabled | SKIP di matrix rilis. |

## Preset Labels

| No | Preset | Release UI Status |
| --- | --- | --- |
| 1 | Fast Upscale | Enabled |
| 2 | Natural Photo | Enabled |
| 3 | Balanced HD | Enabled |
| 4 | Strong Detail | Enabled |
| 5 | Product HD | Disabled |
| 6 | Building / Texture HD | Enabled |
| 7 | Repair + Upscale | Enabled |
| 8 | Portrait HD | Disabled |
| 9 | Photo Detail | Enabled |
| 10 | High Quality | Enabled |
| 11 | Text Safe | Disabled |
| 12 | Text Sharp | Disabled |
| 13 | Anime Clean | Disabled |
| 14 | Photo Natural | Enabled |
| 15 | Compressed Recovery | Enabled |
| 16 | Compressed WhatsApp Repair | Enabled |
| 17 | Portrait Natural | Disabled |
| 18 | Portrait Beautify | Disabled |
| 19 | Photo Enhance | Enabled |
| 20 | Product Detail | Disabled |
| 21 | Text/Object Sharp | Disabled |
| 22 | Auto Best | Enabled |
| 23 | Old Photo Gentle | Enabled |
| 24 | Transparent Asset | Enabled |

## Matrix

| Backend | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A `opencv_sr` | A1 PASS | A2 PASS | A3 PASS | A4 PASS | A5 INCOMPATIBLE | A6 PASS | A7 PASS | A8 INCOMPATIBLE | A9 PASS | A10 PASS | A11 INCOMPATIBLE | A12 INCOMPATIBLE | A13 INCOMPATIBLE | A14 PASS | A15 PASS | A16 PASS | A17 INCOMPATIBLE | A18 INCOMPATIBLE | A19 PASS | A20 INCOMPATIBLE | A21 INCOMPATIBLE | A22 PASS | A23 PASS | A24 PASS |
| B `onnx_cpu` | B1 PASS | B2 PASS | B3 PASS | B4 PASS | B5 INCOMPATIBLE | B6 PASS | B7 PASS | B8 INCOMPATIBLE | B9 PASS | B10 PASS | B11 INCOMPATIBLE | B12 INCOMPATIBLE | B13 INCOMPATIBLE | B14 PASS | B15 PASS | B16 PASS | B17 INCOMPATIBLE | B18 INCOMPATIBLE | B19 PASS | B20 INCOMPATIBLE | B21 INCOMPATIBLE | B22 PASS | B23 PASS | B24 PASS |
| C `onnx_directml` | C1 PASS | C2 PASS | C3 PASS | C4 PASS | C5 INCOMPATIBLE | C6 PASS | C7 PASS | C8 INCOMPATIBLE | C9 PASS | C10 PASS | C11 INCOMPATIBLE | C12 INCOMPATIBLE | C13 INCOMPATIBLE | C14 PASS | C15 PASS | C16 PASS | C17 INCOMPATIBLE | C18 INCOMPATIBLE | C19 PASS | C20 INCOMPATIBLE | C21 INCOMPATIBLE | C22 PASS | C23 PASS | C24 PASS |
| D `pytorch_cuda` | D1 SKIP | D2 SKIP | D3 SKIP | D4 SKIP | D5 SKIP | D6 SKIP | D7 SKIP | D8 SKIP | D9 SKIP | D10 SKIP | D11 SKIP | D12 SKIP | D13 SKIP | D14 SKIP | D15 SKIP | D16 SKIP | D17 SKIP | D18 SKIP | D19 SKIP | D20 SKIP | D21 SKIP | D22 SKIP | D23 SKIP | D24 SKIP |

## Summary

| Status | Count |
| --- | ---: |
| PASS | 45 |
| INCOMPATIBLE | 27 |
| SKIP | 24 |
| FAIL | 0 |
| FALLBACK | 0 |
| WEAK | 0 |

## Conclusion

Release matrix status: **READY**.

Tidak ada cell `FAIL`, `FALLBACK`, atau `WEAK` pada backend yang enabled untuk rilis.
Preset dengan status `INCOMPATIBLE` dibuat disabled di UI manual selection agar user tidak memilih preset yang salah untuk alur general-photo.
Backend `pytorch_cuda` dibuat disabled karena masih `SKIP` dalam matrix rilis.

Registry preset tetap lengkap untuk kebutuhan internal analyzer, compatibility guard, dan routing.
