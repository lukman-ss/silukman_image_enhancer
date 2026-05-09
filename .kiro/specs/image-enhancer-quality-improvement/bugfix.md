# Bugfix Requirements Document

## Introduction

Image enhancer AI sudah aktif secara teknis (is_real_enhancer: true, fallback_used: false, verdict: AI_ENHANCED) tetapi output visual tidak menunjukkan peningkatan kualitas yang signifikan. Meskipun model super resolution berjalan dan output size meningkat sesuai scale factor (3024×4032 → 6048×8064), detail wajah, rambut, tekstur baju, dan objek kecil tidak mengalami enhancement yang terlihat. Sharpness score dan detail score tetap rendah, dan output terkesan sama dengan input.

Bug ini berdampak pada user experience karena proses AI enhancement yang memakan waktu dan resource tidak menghasilkan improvement visual yang diharapkan. User tidak mendapatkan value dari AI processing meskipun sistem melaporkan AI enhancement berhasil.

## Bug Analysis

### Current Behavior (Defect)

1.1 WHEN AI enhancer aktif (is_real_enhancer: true, model_type: super_resolution, fallback_used: false) THEN output visual terkesan tidak berubah dari input meskipun output size meningkat

1.2 WHEN model requested berbeda dari model actual (opencv_edsr_x4 vs realesrgan_photo_x2_via_x4_onnx) THEN sistem tidak memberikan penjelasan atau warning tentang model switch

1.3 WHEN AI enhancement selesai dengan verdict: AI_ENHANCED THEN detail score dan sharpness score tetap rendah tanpa peningkatan signifikan

1.4 WHEN output file disimpan setelah AI processing THEN file dikompres ulang secara agresif sehingga detail hasil AI hilang

1.5 WHEN preview dan final output dihasilkan THEN keduanya tidak dipisahkan dengan jelas dan preview bisa menipu karena downscale

1.6 WHEN AI model berjalan pada wajah, rambut, tekstur kain, dan objek kecil THEN enhancement pada area tersebut tidak terlihat atau sangat minimal

1.7 WHEN output divalidasi THEN tidak ada post-processing tambahan (detail enhancement, mild sharpening, noise control) setelah AI inference

1.8 WHEN quality report dihasilkan THEN tidak ada metrics comparison (sharpness_delta, edge_detail_delta, texture_delta) antara input dan output

1.9 WHEN AI fallback terjadi THEN sistem tidak membedakan antara AI fallback dengan resize fallback dalam report

1.10 WHEN debug report dihasilkan THEN informasi tidak lengkap (tidak ada expected output size, alasan model switch, visual diff, crop comparison)

### Expected Behavior (Correct)

2.1 WHEN AI enhancer aktif (is_real_enhancer: true, model_type: super_resolution, fallback_used: false) THEN output visual SHALL menunjukkan peningkatan detail, sharpness, dan clarity yang signifikan dan terlihat jelas

2.2 WHEN model requested berbeda dari model actual THEN sistem SHALL mencatat alasan model switch dalam report dan memberikan warning jika perlu

2.3 WHEN AI enhancement selesai dengan verdict: AI_ENHANCED THEN detail score dan sharpness score SHALL meningkat secara terukur (delta positif signifikan)

2.4 WHEN output file disimpan setelah AI processing THEN file SHALL disimpan di resolusi asli hasil AI tanpa re-encode atau kompresi agresif yang menghilangkan detail

2.5 WHEN preview dan final output dihasilkan THEN keduanya SHALL dipisahkan dengan jelas (file terpisah atau flag eksplisit) dan preview tidak menipu user

2.6 WHEN AI model berjalan pada wajah, rambut, tekstur kain, dan objek kecil THEN enhancement pada area tersebut SHALL terlihat jelas dengan detail meningkat, tekstur lebih tajam, dan edge lebih defined

2.7 WHEN output divalidasi THEN sistem SHALL menjalankan post-processing tambahan (detail enhancement, mild sharpening, noise control) setelah AI inference untuk memperkuat hasil

2.8 WHEN quality report dihasilkan THEN sistem SHALL menyertakan metrics comparison (sharpness_delta, edge_detail_delta, texture_delta) yang menunjukkan peningkatan terukur

2.9 WHEN AI fallback terjadi THEN sistem SHALL membedakan antara AI fallback (model switch) dengan resize fallback (no AI) dalam report dengan flag eksplisit

2.10 WHEN debug report dihasilkan THEN sistem SHALL menyertakan informasi lengkap: input size, expected output size, actual output size, model requested, model actual, alasan model switch, visual diff, dan crop comparison 1:1

### Unchanged Behavior (Regression Prevention)

3.1 WHEN AI enhancer tidak aktif (resize_only mode) THEN sistem SHALL CONTINUE TO menghasilkan output resize biasa tanpa AI processing

3.2 WHEN input image memiliki noise tinggi THEN sistem SHALL CONTINUE TO menjalankan denoise sebelum upscale sesuai preset

3.3 WHEN input image memiliki artifact JPEG tinggi THEN sistem SHALL CONTINUE TO menjalankan artifact reduction sesuai preset

3.4 WHEN output format adalah PNG THEN sistem SHALL CONTINUE TO menyimpan dengan lossless compression

3.5 WHEN output format adalah JPG dengan quality setting tertentu THEN sistem SHALL CONTINUE TO menggunakan quality setting tersebut untuk final output (bukan preview)

3.6 WHEN EXIF preservation diaktifkan THEN sistem SHALL CONTINUE TO menyalin EXIF metadata dari input ke output

3.7 WHEN tiling diaktifkan untuk image besar THEN sistem SHALL CONTINUE TO memproses image dalam tiles dengan overlap dan blending

3.8 WHEN backend adalah onnx_directml THEN sistem SHALL CONTINUE TO menggunakan DmlExecutionProvider untuk inference

3.9 WHEN model type adalah super_resolution THEN sistem SHALL CONTINUE TO menghasilkan output dengan scale factor yang sesuai (2x, 4x, dst)

3.10 WHEN warna input natural THEN sistem SHALL CONTINUE TO mempertahankan warna natural tanpa oversaturation atau color shift

3.11 WHEN input tidak memiliki artifact signifikan THEN sistem SHALL CONTINUE TO tidak menambahkan artifact baru pada output

3.12 WHEN face detection menemukan wajah THEN sistem SHALL CONTINUE TO menjalankan face-specific enhancement jika preset mendukung
