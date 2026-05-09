# Bugfix Requirements Document

## Introduction

Sebuah foto portrait/group nyata diproses menggunakan `enhancement_mode: anime` padahal preset yang dipilih adalah "High Quality" — yang seharusnya menggunakan `enhancement_mode: photo`. Akibatnya, AI berjalan dengan mode yang salah dan menghasilkan output yang lebih buruk dari bicubic resize biasa: detail natural hilang, kulit terlihat plastik, dan tekstur wajah rusak akibat smoothing khas anime diterapkan ke foto nyata.

Evidence dari report menunjukkan dampak nyata: `detail_gain_score: -24.83`, `edge_detail_delta: -22.51`, `face_naturalness_score: 6.30` (di bawah threshold 7.5), `skin_texture_loss_score: 6.62` (di atas threshold 5.5), `crop_pass_ratio: 0.125` (hanya 1 dari 8 crop lolos), dan verdict `completed_ai_not_better_than_resize`.

Bug ini terjadi karena sistem tidak mendeteksi tipe gambar sebelum routing, tidak ada aturan kompatibilitas preset-mode, dan tidak ada guard yang memblokir output berkualitas buruk akibat mode yang salah.

## Bug Analysis

### Current Behavior (Defect)

1.1 WHEN preset "High Quality" digunakan pada foto portrait/group nyata THEN sistem memilih `enhancement_mode: anime` alih-alih `enhancement_mode: photo`

1.2 WHEN `enhancement_mode: anime` diterapkan pada foto nyata dengan kulit, rambut, dan tekstur organik THEN sistem menghasilkan output dengan detail natural yang rusak, kulit terlihat plastik, dan edge yang tidak natural

1.3 WHEN AI enhancement selesai dengan mode yang salah THEN sistem menerima output tersebut sebagai valid meskipun `face_naturalness_score < 7.5` dan `skin_texture_loss_score > 5.5`

1.4 WHEN routing enhancement mode dilakukan THEN sistem tidak mendeteksi tipe gambar input (portrait, group_photo, anime, dll.) sebelum menentukan mode

1.5 WHEN preset "High Quality" dipilih THEN sistem tidak memvalidasi apakah `enhancement_mode: anime` kompatibel dengan preset tersebut untuk foto nyata

1.6 WHEN output AI dihasilkan dengan mode yang salah THEN verdict final tidak mencerminkan kondisi `AI_WRONG_MODE_FOR_PHOTO` — hanya mencatat `completed_ai_not_better_than_resize`

1.7 WHEN `skin_texture_loss_score > 5.5` atau `face_naturalness_score < 7.5` terdeteksi THEN sistem tidak memblokir atau menolak output tersebut

1.8 WHEN mode yang salah digunakan THEN sistem tidak melakukan auto-koreksi ke mode yang sesuai dengan tipe gambar

1.9 WHEN enhancement mode yang tidak kompatibel dipilih THEN tidak ada peringatan UI yang ditampilkan kepada user

1.10 WHEN report dihasilkan THEN tidak menyertakan `detected_image_type`, `requested_enhancement_mode`, `resolved_enhancement_mode`, `mode_override_applied`, dan `mode_override_reason`

### Expected Behavior (Correct)

2.1 WHEN preset "High Quality" digunakan pada foto portrait/group nyata THEN sistem SHALL mendeteksi tipe gambar dan memilih `enhancement_mode: photo` secara otomatis

2.2 WHEN `enhancement_mode: photo` diterapkan pada foto nyata THEN sistem SHALL menghasilkan output dengan detail natural terjaga, kulit bertekstur, dan edge yang realistis

2.3 WHEN AI enhancement selesai THEN sistem SHALL memvalidasi `face_naturalness_score >= 7.5` dan `skin_texture_loss_score <= 5.5` sebelum menerima output sebagai valid

2.4 WHEN routing enhancement mode dilakukan THEN sistem SHALL mendeteksi tipe gambar input (portrait, selfie, group_photo, real_photo, anime, cartoon, dll.) sebelum menentukan mode

2.5 WHEN preset "High Quality" dipilih dan tipe gambar adalah foto nyata THEN sistem SHALL memblokir penggunaan `enhancement_mode: anime` dan menggantinya dengan `enhancement_mode: photo`

2.6 WHEN output AI dihasilkan dengan mode yang salah THEN verdict final SHALL mencatat `AI_WRONG_MODE_FOR_PHOTO` atau sistem SHALL melakukan auto-koreksi sebelum output diterima

2.7 WHEN `skin_texture_loss_score > 5.5` atau `face_naturalness_score < 7.5` terdeteksi THEN sistem SHALL memblokir output dan mengembalikan error atau memicu retry dengan mode yang benar

2.8 WHEN mode yang tidak kompatibel dengan tipe gambar terdeteksi THEN sistem SHALL melakukan auto-koreksi ke mode yang sesuai (default: `auto_correct_invalid_mode = true`)

2.9 WHEN enhancement mode yang tidak kompatibel dipilih THEN sistem SHALL menampilkan peringatan UI yang jelas kepada user sebelum atau sesudah pemrosesan

2.10 WHEN report dihasilkan THEN sistem SHALL menyertakan `detected_image_type`, `requested_enhancement_mode`, `resolved_enhancement_mode`, `mode_override_applied`, dan `mode_override_reason` di setiap report

### Unchanged Behavior (Regression Prevention)

3.1 WHEN gambar input adalah anime, cartoon, atau illustration THEN sistem SHALL CONTINUE TO menggunakan `enhancement_mode: anime` dan menghasilkan output yang sesuai

3.2 WHEN preset selain "High Quality" digunakan pada foto nyata THEN sistem SHALL CONTINUE TO memproses gambar sesuai konfigurasi preset tersebut tanpa perubahan perilaku

3.3 WHEN `enhancement_mode: photo` sudah dipilih secara eksplisit dan benar untuk foto nyata THEN sistem SHALL CONTINUE TO memproses tanpa override atau perubahan mode

3.4 WHEN AI enhancement berjalan dengan mode yang benar pada foto nyata THEN sistem SHALL CONTINUE TO menghasilkan `crop_pass_ratio >= 0.5` dan `detail_gain_score` positif

3.5 WHEN resize-only mode digunakan THEN sistem SHALL CONTINUE TO menghasilkan output resize biasa tanpa AI processing dan tanpa pengaruh dari perubahan routing logic

3.6 WHEN EXIF metadata preservation diaktifkan THEN sistem SHALL CONTINUE TO menyalin EXIF metadata dari input ke output tanpa perubahan

3.7 WHEN tiling diaktifkan untuk gambar besar THEN sistem SHALL CONTINUE TO memproses gambar dalam tiles dengan overlap dan blending yang benar

3.8 WHEN backend onnx_directml digunakan THEN sistem SHALL CONTINUE TO menggunakan DmlExecutionProvider untuk inference tanpa perubahan

3.9 WHEN output format adalah PNG THEN sistem SHALL CONTINUE TO menyimpan dengan lossless compression

3.10 WHEN output format adalah JPG THEN sistem SHALL CONTINUE TO menggunakan quality setting yang dikonfigurasi untuk final output
