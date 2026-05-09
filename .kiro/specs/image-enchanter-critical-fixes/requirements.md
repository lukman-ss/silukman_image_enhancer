# Dokumen Requirements: Image Enchanter — Critical Fixes

## Pendahuluan

Project Image Enchanter sudah memiliki struktur dasar yang mencakup analyzer, pipeline, backends, queue, exporter, dan komponen lainnya. Namun hasil enhancement yang dihasilkan belum nyata — output sering kali hanya berupa konversi format tanpa peningkatan kualitas visual yang sesungguhnya.

Dokumen ini mendefinisikan 18 critical fixes yang harus diimplementasikan untuk memastikan Image Enchanter menghasilkan enhancement yang benar-benar terukur, dapat diverifikasi, dan berkualitas tinggi. Setiap fix mengatasi satu atau lebih akar masalah yang menyebabkan output palsu atau tidak optimal.

---

## Glosarium

- **Model_Resolver**: Modul baru `app/model_resolver.py` yang memetakan `model_id` ke path file model yang benar-benar tersedia di disk
- **MODEL_MAP**: Dictionary pemetaan `model_id` → `(model_path, config)` di dalam Model_Resolver
- **OpenCVSRBackend**: Backend inference berbasis OpenCV DNN Super Resolution (`inference/opencv_sr.py`)
- **Backend_Registry**: Modul `inference/registry.py` yang mengelola daftar backend yang tersedia dan fallback chain
- **FALLBACK_CHAIN**: Urutan prioritas backend: `[PYTORCH_CUDA, ONNX_DIRECTML, OPENCV_SR, ONNX_CPU]`
- **Enhancement_Validator**: Modul baru `pipeline/enhancement_validator.py` yang memvalidasi bahwa output benar-benar mengalami peningkatan kualitas
- **Quality_Scorer**: Modul baru `app/quality_scorer.py` yang menghasilkan laporan skor kualitas sebelum dan sesudah enhancement
- **Quality_Report**: Dataclass hasil dari Quality_Scorer berisi skor detail, verdict, dan catatan
- **Verdict**: Nilai akhir penilaian kualitas: `FAILED_FAKE_ENHANCEMENT`, `WEAK`, `ACCEPTABLE`, `GOOD`, `EXCELLENT`
- **Face_Enhancer**: Modul baru `pipeline/face_enhancer.py` yang menangani enhancement area wajah secara face-aware
- **Feathered_Mask**: Mask dengan tepi yang dihaluskan (feathered) untuk blending natural antara area wajah dan non-wajah
- **Alpha_Channel**: Kanal transparansi pada file PNG/WEBP
- **Sidecar_JSON**: File JSON pendamping hasil export dengan nama `{nama_gambar}.report.json` berisi metadata enhancement
- **Compare_Tool**: Script CLI `tools/compare_images.py` untuk membandingkan gambar sebelum dan sesudah enhancement
- **Enhancement_Report_Panel**: Panel UI baru yang menampilkan bukti nyata hasil enhancement
- **Backend_Capability_Matrix**: Dictionary yang mendefinisikan kemampuan setiap backend (format model, dukungan GPU, dll.)
- **Tile_Debug**: Mode debug tiling yang menyimpan tile individual saat environment variable `SAVE_TILE_DEBUG=1` aktif
- **Sharpness_Delta**: Selisih nilai ketajaman antara gambar output dan input
- **Noise_Delta**: Selisih nilai noise antara gambar output dan input
- **MAD_Estimator**: Median Absolute Deviation estimator untuk pengukuran noise yang lebih robust
- **Tenengrad**: Metode pengukuran ketajaman berbasis energi gradien Sobel
- **Pipeline**: Rangkaian proses enhancement yang diterapkan pada satu gambar
- **Preset**: Konfigurasi pipeline yang sudah dikurasi dan diberi nama
- **Backend**: Modul inference engine yang menjalankan model AI
- **Job**: Satu unit pekerjaan enhancement untuk satu file gambar dalam antrian batch
- **Scale_Factor**: Faktor perbesaran resolusi output (1x, 2x, 4x, 8x)
- **Tile**: Potongan kecil gambar yang diproses secara terpisah untuk menghemat RAM/VRAM

---

## Requirements

### Requirement 1: Model Resolver

**User Story:** Sebagai developer, saya ingin ada modul terpusat yang memetakan `model_id` ke path model yang benar-benar tersedia di disk, sehingga tidak ada lagi model_id palsu yang menyebabkan error saat runtime.

#### Acceptance Criteria

1. THE Model_Resolver SHALL menyediakan fungsi `resolve_model(model_id: str, scale: int, backend_type: str) -> tuple[str, dict]` yang mengembalikan `(model_path, config)`.
2. THE Model_Resolver SHALL mendefinisikan MODEL_MAP dengan minimal dua entri awal: `opencv_edsr_x2` yang mengarah ke `models/edsr_x2.pb` dan `opencv_edsr_x4` yang mengarah ke `models/edsr_x4.pb`.
3. WHEN `resolve_model` dipanggil dengan `model_id` yang tidak ada di MODEL_MAP, THE Model_Resolver SHALL raise `ModelNotFoundError` dengan pesan yang menyebutkan `model_id` yang diminta dan daftar model yang tersedia.
4. WHEN `resolve_model` dipanggil, THE Model_Resolver SHALL memverifikasi bahwa file model yang dikembalikan benar-benar ada di disk sebelum mengembalikan path tersebut.
5. IF file model tidak ditemukan di path yang terdaftar, THEN THE Model_Resolver SHALL raise `ModelFileNotFoundError` dengan path lengkap yang dicari.
6. THE Preset_Registry SHALL diperbarui agar semua `model_id` yang digunakan preset mengarah ke entri yang valid di MODEL_MAP, bukan model_id fiktif seperti `realesrgan_x4_plus` yang file modelnya belum tersedia.

---

### Requirement 2: OpenCVSRBackend Menggunakan Model Path yang Benar

**User Story:** Sebagai developer, saya ingin OpenCVSRBackend menggunakan path model yang diberikan secara eksplisit, sehingga backend ini benar-benar memuat model yang tersedia dan menghasilkan output dengan dimensi yang sesuai scale factor.

#### Acceptance Criteria

1. WHEN `OpenCVSRBackend.initialize(model_path, config)` dipanggil, THE OpenCVSRBackend SHALL menggunakan `model_path` dari parameter untuk memuat model, bukan path hardcoded atau nama model generik.
2. BEFORE memuat model, THE OpenCVSRBackend SHALL memvalidasi bahwa `model_path` yang diberikan ada di disk; IF tidak ada, THEN THE OpenCVSRBackend SHALL raise `FileNotFoundError` dengan path yang dicari.
3. AFTER menjalankan `run(input_array)`, THE OpenCVSRBackend SHALL memverifikasi bahwa dimensi output adalah `(H * scale, W * scale, C)` sesuai scale factor yang dikonfigurasi.
4. IF dimensi output tidak sesuai scale factor, THEN THE OpenCVSRBackend SHALL raise `DimensionMismatchError` yang menyebutkan dimensi yang diharapkan dan dimensi aktual yang diterima.

---

### Requirement 3: OpenCV SR Terdaftar di Backend Registry

**User Story:** Sebagai developer, saya ingin OpenCV SR terdaftar sebagai backend resmi di Backend_Registry dengan posisi yang tepat dalam fallback chain, sehingga sistem dapat menggunakannya secara otomatis saat backend lain tidak tersedia.

#### Acceptance Criteria

1. THE Backend_Registry SHALL mendefinisikan `BackendType.OPENCV_SR = "opencv_sr"` sebagai enum value baru.
2. THE Backend_Registry SHALL memperbarui `_BACKEND_CLASS_MAP` untuk memetakan `BackendType.OPENCV_SR` ke `inference.opencv_sr.OpenCVSRBackend`.
3. THE Backend_Registry SHALL memperbarui FALLBACK_CHAIN menjadi `[PYTORCH_CUDA, ONNX_DIRECTML, OPENCV_SR, ONNX_CPU]` dengan `OPENCV_SR` berada di posisi ketiga.
4. WHERE model yang digunakan berekstensi `.pb`, THE Backend_Registry SHALL merekomendasikan `OPENCV_SR` sebagai backend yang sesuai.
5. WHERE model yang digunakan berekstensi `.onnx`, THE Backend_Registry SHALL merekomendasikan `ONNX_CPU` sebagai backend yang sesuai.

---

### Requirement 4: Konsistensi Color Space RGB/BGR di Pipeline

**User Story:** Sebagai developer, saya ingin semua operasi di pipeline menggunakan color space yang konsisten, sehingga tidak ada pergeseran warna pada output akibat konversi BGR/RGB yang salah.

#### Acceptance Criteria

1. THE Pipeline SHALL menerima dan mengembalikan gambar dalam format RGB (bukan BGR) di semua operasi internal.
2. WHEN operasi `fastNlMeansDenoisingColored` dijalankan, THE Pipeline SHALL mengkonversi gambar dari RGB ke BGR sebelum memanggil fungsi OpenCV tersebut, dan mengkonversi kembali dari BGR ke RGB setelah selesai.
3. THE Pipeline SHALL memastikan semua pemanggilan `cv2.COLOR_BGR2*` diganti dengan `cv2.COLOR_RGB2*` pada operasi yang menerima input RGB dari PIL.
4. WHEN gambar dengan Alpha_Channel diproses, THE Pipeline SHALL memisahkan channel RGB dan Alpha sebelum operasi OpenCV, lalu menggabungkannya kembali setelah operasi selesai.

---

### Requirement 5: Pencegahan Fake Enhancement

**User Story:** Sebagai pengguna, saya ingin sistem mendeteksi dan menolak output yang hanya berupa konversi format tanpa peningkatan kualitas nyata, sehingga saya tidak mendapatkan hasil yang menipu.

#### Acceptance Criteria

1. THE Enhancement_Validator SHALL menyediakan fungsi `validate_enhancement(input_image, output_image, scale_factor, operation_summary) -> dict` yang mengembalikan hasil validasi.
2. WHEN `validate_enhancement` dipanggil, THE Enhancement_Validator SHALL memeriksa bahwa dimensi output sesuai dengan `input_dimensions * scale_factor`.
3. WHEN `validate_enhancement` dipanggil, THE Enhancement_Validator SHALL memeriksa bahwa output bukan sekadar konversi format (yaitu ada perubahan konten piksel yang terukur).
4. WHEN `validate_enhancement` dipanggil, THE Enhancement_Validator SHALL memeriksa bahwa nilai ketajaman (sharpness) output tidak lebih rendah dari input secara signifikan.
5. WHEN `validate_enhancement` dipanggil, THE Enhancement_Validator SHALL memeriksa bahwa noise output tidak meningkat secara ekstrem dibandingkan input.
6. WHEN `validate_enhancement` dipanggil, THE Enhancement_Validator SHALL memeriksa bahwa tidak ada pergeseran warna ekstrem antara input dan output.
7. IF `scale_factor > 1` tetapi dimensi output tidak lebih besar dari input, THEN THE Enhancement_Validator SHALL mengembalikan status `FAILED` dengan alasan `"dimensi output tidak sesuai scale factor"`.

---

### Requirement 6: Scoring Kualitas Sebelum dan Sesudah Enhancement

**User Story:** Sebagai pengguna, saya ingin melihat skor kualitas terukur sebelum dan sesudah enhancement, sehingga saya dapat memverifikasi bahwa enhancement benar-benar terjadi dan menilai kualitasnya.

#### Acceptance Criteria

1. THE Quality_Scorer SHALL menyediakan class `QualityScorer` dengan method `score(before, after, scale_factor) -> QualityReport`.
2. THE Quality_Report SHALL berisi field-field berikut: `detail_score`, `sharpness_score`, `noise_score`, `artifact_score`, `naturalness_score`, `color_score`, `enhancement_score`, `verdict`, dan `notes`.
3. THE Quality_Scorer SHALL menghitung `sharpness_score` menggunakan metode Tenengrad atau Sobel energy yang dinormalisasi berdasarkan resolusi gambar.
4. THE Quality_Scorer SHALL menghitung `noise_score` menggunakan MAD_Estimator pada high-frequency residual dari Gaussian blur.
5. THE Quality_Scorer SHALL menghitung `artifact_score` dengan membandingkan selisih piksel pada batas blok (block boundary) versus area non-batas.
6. THE Quality_Scorer SHALL menetapkan `verdict` berdasarkan kombinasi skor: `FAILED_FAKE_ENHANCEMENT` jika dimensi tidak sesuai atau tidak ada perubahan nyata; `WEAK` jika enhancement_score < 0.2; `ACCEPTABLE` jika enhancement_score 0.2–0.4; `GOOD` jika enhancement_score 0.4–0.7; `EXCELLENT` jika enhancement_score > 0.7.
7. THE Quality_Scorer SHALL menggunakan scoring berbasis kombinasi dimension correctness, sharpness delta, noise delta, artifact delta, color delta, dan perceptual crop comparison — bukan SSIM saja.
8. WHEN SSIM tinggi tetapi resolusi output sama dengan input (scale_factor > 1), THE Quality_Scorer SHALL menetapkan verdict `FAILED_FAKE_ENHANCEMENT` karena ini mengindikasikan fake enhancement.

---

### Requirement 7: Perbaikan Analyzer

**User Story:** Sebagai pengguna, saya ingin Analyzer menghasilkan analisis yang lebih akurat untuk noise, blur, artifact, tipe gambar, dan deteksi teks, sehingga preset yang dipilih otomatis lebih tepat sasaran.

#### Acceptance Criteria

1. THE Analyzer SHALL menghitung noise level menggunakan high-frequency residual dari Gaussian blur dikombinasikan dengan MAD_Estimator, bukan hanya standard deviation dari Laplacian.
2. THE Analyzer SHALL mendeteksi blur menggunakan Tenengrad/Sobel energy yang dinormalisasi berdasarkan resolusi gambar, sebagai tambahan atau pengganti variance of Laplacian.
3. THE Analyzer SHALL mendeteksi JPEG artifact dengan membandingkan selisih piksel pada batas blok 8×8 (block boundary) versus area non-batas, bukan hanya rata-rata selisih pada interval 8 piksel.
4. THE Analyzer SHALL mengklasifikasikan tipe gambar dengan mempertimbangkan saturation flatness, edge clean ratio, dan gradient smoothness — bukan hanya unique color ratio dan edge density.
5. THE Analyzer SHALL mendeteksi teks menggunakan kombinasi edge density dan connected component ratio, bukan hanya operasi morfologi pada binary image.

---

### Requirement 8: Face-Aware Enhancement

**User Story:** Sebagai pengguna, saya ingin enhancement pada area wajah dilakukan secara natural tanpa oversharpen, sehingga hasil foto portrait terlihat realistis dan tidak plastik.

#### Acceptance Criteria

1. THE Face_Enhancer SHALL menyediakan modul `pipeline/face_enhancer.py` yang mendeteksi region wajah dalam gambar output.
2. WHEN wajah terdeteksi, THE Face_Enhancer SHALL membuat Feathered_Mask untuk area wajah dengan radius feathering yang proporsional terhadap ukuran wajah.
3. WHEN wajah terdeteksi, THE Face_Enhancer SHALL memblend hasil enhancement wajah ke output menggunakan Feathered_Mask, sehingga transisi antara area wajah dan non-wajah terlihat natural.
4. THE Face_Enhancer SHALL mempertahankan tekstur kulit natural dan tidak menerapkan sharpening berlebihan pada area wajah.
5. THE Preset_Registry SHALL menyediakan preset baru bernama `"Portrait Natural"` yang menggunakan Face_Enhancer sebagai bagian dari pipeline-nya.
6. THE App_Models SHALL mendefinisikan `OperationType.FACE_ENHANCE` sebagai operation type baru yang dapat digunakan dalam konfigurasi preset.

---

### Requirement 9: Preset yang Lebih Baik

**User Story:** Sebagai pengguna, saya ingin preset yang tersedia mencerminkan use case nyata dengan konfigurasi yang tepat, sehingga saya dapat memilih preset yang sesuai dengan jenis gambar saya tanpa konfigurasi manual.

#### Acceptance Criteria

1. THE Preset_Registry SHALL menyediakan preset `"Fast Upscale"` yang menggunakan model yang benar-benar tersedia dan hanya melakukan upscale tanpa operasi tambahan.
2. THE Preset_Registry SHALL menyediakan preset `"Photo Natural"` yang menggunakan model tersedia dengan denoise ringan, upscale, dan color cleanup.
3. THE Preset_Registry SHALL menyediakan preset `"Photo Detail"` yang menggunakan model tersedia dengan pipeline lengkap untuk pemulihan detail maksimal.
4. THE Preset_Registry SHALL menyediakan preset `"Compressed Recovery"` yang menggunakan model tersedia dengan artifact reduction sebelum upscale.
5. THE Preset_Registry SHALL menyediakan preset `"Portrait Natural"` yang menggunakan Face_Enhancer untuk enhancement wajah yang natural.
6. THE Preset_Registry SHALL menyediakan preset `"Text Safe"` yang menggunakan model tersedia dengan sharpen kuat untuk preservasi teks.
7. THE Preset_Registry SHALL menyediakan preset `"Anime Clean"` yang menggunakan model tersedia dengan edge enhancement untuk garis bersih.
8. THE Preset_Registry SHALL menyediakan preset `"Old Photo Gentle"` yang menggunakan model tersedia dengan denoise ringan dan texture recovery.
9. THE Preset_Registry SHALL menyediakan preset `"Transparent Asset"` yang menggunakan model tersedia dengan alpha channel handling yang benar.
10. WHEN sebuah preset dikonfigurasi, THE Preset_Registry SHALL memastikan `model_id` yang digunakan terdaftar di MODEL_MAP dan file modelnya tersedia di disk.

---

### Requirement 10: Penanganan Alpha Channel yang Benar

**User Story:** Sebagai pengguna, saya ingin gambar PNG transparan diproses tanpa halo putih atau hitam di tepi objek, sehingga hasil upscale logo dan aset transparan tetap bersih.

#### Acceptance Criteria

1. WHEN gambar PNG dengan Alpha_Channel diproses, THE Pipeline SHALL memisahkan channel RGB dan Alpha sebelum upscale menggunakan fungsi `split_alpha(image) -> (rgb, alpha)`.
2. WHEN gambar PNG dengan Alpha_Channel diproses, THE Pipeline SHALL melakukan upscale channel RGB menggunakan model AI yang dikonfigurasi.
3. WHEN gambar PNG dengan Alpha_Channel diproses, THE Pipeline SHALL melakukan upscale channel Alpha menggunakan interpolasi Lanczos (bukan model AI) untuk menghindari artefak.
4. AFTER upscale, THE Pipeline SHALL menggabungkan kembali channel RGB dan Alpha yang sudah di-upscale menggunakan fungsi `merge_alpha(rgb, alpha) -> rgba`.
5. THE Pipeline SHALL memastikan tidak ada halo putih atau hitam di tepi objek transparan pada output RGBA.

---

### Requirement 11: Akurasi Tile Merge

**User Story:** Sebagai pengguna, saya ingin gambar besar yang diproses dengan tiling tidak memiliki garis sambungan yang terlihat, sehingga output terlihat seamless seperti diproses sekaligus.

#### Acceptance Criteria

1. AFTER tile merge selesai, THE Tile_Manager SHALL memvalidasi bahwa dimensi output adalah `(H * scale, W * scale)` sesuai scale factor yang digunakan.
2. WHEN environment variable `SAVE_TILE_DEBUG=1` aktif, THE Tile_Manager SHALL menyimpan setiap tile individual ke folder debug sebelum dan sesudah processing.
3. WHEN input berukuran 512×512 dengan scale factor 2, THE Tile_Manager SHALL menghasilkan output berukuran tepat 1024×1024.
4. THE Tile_Manager SHALL memastikan overlap antar tile tidak menghasilkan garis sambungan yang terlihat pada output akhir.

---

### Requirement 12: Export Menyertakan Metadata Enhancement

**User Story:** Sebagai pengguna, saya ingin setiap gambar yang diekspor disertai file laporan JSON yang berisi informasi lengkap tentang proses enhancement, sehingga saya dapat melacak dan memverifikasi hasil setiap file.

#### Acceptance Criteria

1. WHEN gambar berhasil diekspor, THE Exporter SHALL menulis file Sidecar_JSON dengan nama `{nama_output}.report.json` di folder output yang sama.
2. THE Sidecar_JSON SHALL berisi field-field berikut: `source` (path file input), `output` (path file output), `scale_factor`, `preset`, `backend`, `model`, `input_size` (width × height), `output_size` (width × height), dan `quality_score` (hasil dari Quality_Scorer).
3. IF penulisan Sidecar_JSON gagal, THEN THE Exporter SHALL mencatat warning ke Logger tanpa menggagalkan proses export gambar utama.

---

### Requirement 13: CLI Compare Tool

**User Story:** Sebagai developer dan pengguna teknis, saya ingin ada tool CLI untuk membandingkan gambar sebelum dan sesudah enhancement secara kuantitatif, sehingga saya dapat memverifikasi kualitas enhancement dari command line.

#### Acceptance Criteria

1. THE Compare_Tool SHALL tersedia sebagai script `tools/compare_images.py` yang dapat dijalankan dari command line.
2. WHEN dijalankan dengan dua path gambar (before dan after), THE Compare_Tool SHALL menampilkan output yang mencakup: Scale Pass (YES/NO), Sharpness Before/After, Noise Before/After, Enhancement Score, dan Verdict.
3. WHERE opsi `--crops face,center,detail` diberikan, THE Compare_Tool SHALL mengekspor crop comparison untuk region wajah, tengah gambar, dan area detail ke folder output.
4. THE Compare_Tool SHALL menggunakan Quality_Scorer untuk menghitung semua metrik yang ditampilkan.

---

### Requirement 14: Scoring Kualitas Tidak Bergantung SSIM Saja

**User Story:** Sebagai developer, saya ingin sistem penilaian kualitas menggunakan metrik yang lebih komprehensif dari sekadar SSIM, sehingga fake enhancement (SSIM tinggi tapi resolusi tidak naik) dapat terdeteksi dengan benar.

#### Acceptance Criteria

1. THE Quality_Scorer SHALL mendeteksi kondisi fake enhancement: SSIM tinggi dikombinasikan dengan resolusi output yang sama dengan input saat scale_factor > 1.
2. THE Quality_Scorer SHALL menggunakan scoring berbasis: dimension correctness, sharpness delta, noise delta, artifact delta, color delta, dan perceptual crop comparison.
3. WHEN SSIM tinggi tetapi dimensi output tidak sesuai scale_factor, THE Quality_Scorer SHALL menetapkan verdict `FAILED_FAKE_ENHANCEMENT` terlepas dari nilai SSIM.
4. THE Quality_Scorer SHALL memberikan bobot lebih tinggi pada dimension correctness dan sharpness delta dibandingkan SSIM dalam perhitungan enhancement_score akhir.

---

### Requirement 15: UI Menampilkan Bukti Enhancement Nyata

**User Story:** Sebagai pengguna, saya ingin UI menampilkan laporan enhancement yang lengkap dan preview zoom yang memadai, sehingga saya dapat melihat sendiri bahwa enhancement benar-benar terjadi.

#### Acceptance Criteria

1. THE Enhancement_Report_Panel SHALL menampilkan informasi berikut: input size, output size, scale factor, backend yang digunakan, model yang digunakan, preset yang digunakan, processing time, semua skor dari Quality_Report, dan verdict.
2. WHEN verdict adalah `FAILED_FAKE_ENHANCEMENT` atau output terlihat identik dengan input, THE Enhancement_Report_Panel SHALL menampilkan peringatan yang jelas kepada pengguna.
3. THE Preview_Panel SHALL mendukung zoom level: 100%, 200%, 400%, fit-to-window, split before-after, side-by-side, dan synchronized pan.
4. WHEN mode split before-after atau side-by-side aktif, THE Preview_Panel SHALL mensinkronisasi posisi pan antara panel before dan after secara real-time.

---

### Requirement 16: Backend Capability Matrix

**User Story:** Sebagai developer, saya ingin setiap backend mendokumentasikan kemampuannya secara eksplisit, sehingga sistem dapat memvalidasi kompatibilitas model dengan backend sebelum memulai processing.

#### Acceptance Criteria

1. THE Backend_Registry SHALL menyediakan fungsi `get_backend_capabilities() -> dict` yang mengembalikan dictionary berisi kemampuan setiap backend.
2. THE Backend_Capability_Matrix SHALL mendefinisikan field-field berikut untuk setiap backend: `supports_rgb`, `supports_rgba`, `supports_scale` (list scale factor yang didukung), `supports_gpu`, dan `model_formats` (list ekstensi file model yang didukung).
3. WHEN sebuah model dengan format tertentu akan dijalankan pada backend tertentu, THE Backend_Registry SHALL memvalidasi bahwa format model tersebut ada dalam `model_formats` backend yang dipilih.
4. IF format model tidak kompatibel dengan backend yang dipilih, THEN THE Backend_Registry SHALL raise `IncompatibleModelFormatError` dengan pesan yang menyebutkan format model, backend yang dipilih, dan format yang didukung.

---

### Requirement 17: Dependensi yang Terinstall dengan Benar

**User Story:** Sebagai developer, saya ingin semua dependensi yang diperlukan terdefinisi dengan jelas dan terpisah antara yang wajib dan opsional, sehingga instalasi dapat dilakukan dengan mudah di berbagai environment.

#### Acceptance Criteria

1. THE `requirements.txt` SHALL mencantumkan dependensi minimal yang wajib: `numpy`, `pillow`, `opencv-contrib-python`, `PySide6`, `psutil`, dan `onnxruntime`.
2. THE `requirements-gpu.txt` SHALL mencantumkan dependensi opsional untuk GPU: `onnxruntime-directml`, `torch`, `torchvision`, `lpips`, dan `pyiqa`.
3. THE `requirements-dev.txt` SHALL mencantumkan dependensi untuk development dan testing: `pytest`, `hypothesis`, `pytest-qt`, dan dependensi dev lainnya.
4. WHEN `opencv-contrib-python` terinstall, THE OpenCVSRBackend SHALL dapat menggunakan `cv2.dnn_superres` tanpa error import.

---

### Requirement 18: Struktur Folder yang Lengkap

**User Story:** Sebagai developer, saya ingin struktur folder project mencerminkan semua komponen yang diperlukan termasuk tools dan tests yang komprehensif, sehingga navigasi dan pengembangan lebih mudah.

#### Acceptance Criteria

1. THE Project SHALL memiliki folder `tools/` yang berisi script-script CLI utility termasuk `compare_images.py`.
2. THE Project SHALL memiliki struktur `tests/` yang mencakup: `tests/unit/` untuk unit tests, `tests/integration/` untuk integration tests, `tests/property/` untuk property-based tests, dan `tests/ui/` untuk UI tests.
3. THE Project SHALL memiliki unit tests untuk komponen-komponen berikut: Model_Resolver, OpenCVSRBackend, Pipeline (dimensi output), Tile_Manager, Quality_Scorer, Exporter (termasuk sidecar JSON), dan Analyzer.
4. THE Unit_Tests SHALL memverifikasi acceptance criteria berikut:
   - Input 1536×2048 dengan scale factor 2 menghasilkan output 3072×4096
   - Input 1536×2048 dengan scale factor 4 menghasilkan output 6144×8192
   - Compare_Tool menampilkan `Scale Pass: YES` untuk enhancement yang valid
   - Quality_Report verdict minimal `ACCEPTABLE` untuk enhancement yang berhasil
   - Sidecar_JSON dibuat saat export berhasil
   - Tile output tidak memiliki garis sambungan yang terlihat
5. THE Integration_Tests SHALL memverifikasi:
   - Batch job tidak berhenti karena satu file gagal
   - GPU failure melakukan fallback ke CPU dengan benar
   - UI menampilkan input size, output size, model, backend, dan score setelah processing selesai
6. THE Unit_Tests SHALL memverifikasi bahwa wajah pada output portrait tidak terlihat plastik (sharpness delta pada area wajah tidak melebihi threshold yang ditentukan).
7. THE Unit_Tests SHALL memverifikasi bahwa JPEG artifact berkurang pada output dibandingkan input untuk gambar dengan artifact level tinggi.

---

## Kriteria Penerimaan Keseluruhan (End-to-End)

Berikut adalah kriteria penerimaan end-to-end yang harus dipenuhi setelah semua 18 critical fixes diimplementasikan:

| # | Kriteria | Cara Verifikasi |
|---|----------|-----------------|
| 1 | Input 1536×2048 scale 2 → output 3072×4096 | Unit test dimensi |
| 2 | Input 1536×2048 scale 4 → output 6144×8192 | Unit test dimensi |
| 3 | CLI compare menunjukkan `Scale Pass: YES` | Jalankan `compare_images.py` |
| 4 | Quality Report verdict minimal `ACCEPTABLE` | Quality_Scorer output |
| 5 | Preview 200–400% menunjukkan detail lebih baik | Visual inspection + sharpness score |
| 6 | Wajah tidak terlihat plastik | Sharpness delta area wajah dalam batas wajar |
| 7 | JPEG artifact berkurang | Artifact score lebih rendah pada output |
| 8 | Batch job tidak berhenti karena satu file gagal | Integration test batch |
| 9 | GPU failure fallback ke CPU | Integration test fallback |
| 10 | Export sidecar JSON dibuat | Unit test exporter |
| 11 | Tile output tidak ada garis sambungan | Visual inspection + tile debug |
| 12 | UI menampilkan input size, output size, model, backend, score | UI test Enhancement_Report_Panel |
