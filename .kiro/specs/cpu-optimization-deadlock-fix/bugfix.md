# Bugfix Requirements Document

## Introduction

Setelah implementasi optimasi CPU (parallel tile processing dengan ThreadPoolExecutor dan ONNX thread optimization), progress bar stuck di 0% dengan status "testing" dan tidak ada progress sama sekali. Bug ini disebabkan oleh nested threading yang menyebabkan deadlock atau resource contention antara QThreadPool worker thread, ThreadPoolExecutor untuk parallel tile processing, dan ONNX Runtime thread configuration.

**Impact:** User tidak dapat memproses gambar karena aplikasi hang/deadlock, CPU usage tidak optimal, dan tidak ada feedback progress kepada user.

**Environment:**
- CPU: Intel Core i5-12100F (12 cores)
- OS: Windows
- Python with PySide6 and ONNX Runtime

**Files Involved:**
- `app/queue_manager.py` (QThreadPool configuration)
- `pipeline/pipeline.py` (ThreadPoolExecutor for parallel tile processing)
- `inference/onnx_cpu.py` (ONNX thread configuration)

---

## Bug Analysis

### Current Behavior (Defect)

1.1 WHEN job processing dimulai dengan CPU backend THEN progress bar stuck di 0% dan tidak ada progress update

1.2 WHEN parallel tile processing dijalankan di dalam QThreadPool worker thread THEN terjadi nested threading (QThread → ThreadPoolExecutor → tile processing) yang menyebabkan deadlock atau blocking

1.3 WHEN ONNX Runtime dikonfigurasi dengan `intra_op_num_threads = cpu_count // 2` (6 threads) dan dikombinasikan dengan ThreadPoolExecutor THEN terjadi thread over-subscription yang menyebabkan resource contention

1.4 WHEN QThreadPool max threads diset ke `cpu_count - 1` (11 threads) dan dikombinasikan dengan ONNX threads dan ThreadPoolExecutor THEN total threads bisa mencapai 11 * (max_workers + 6) yang sangat banyak dan menyebabkan deadlock

1.5 WHEN ThreadPoolExecutor dibuat di dalam JobWorker.run() yang sudah berjalan di QThreadPool worker thread THEN nested threading menyebabkan blocking karena worker thread menunggu ThreadPoolExecutor selesai

### Expected Behavior (Correct)

2.1 WHEN job processing dimulai dengan CPU backend THEN progress bar harus update dari 0% → 10% → 80% → 100% secara bertahap

2.2 WHEN tile processing dijalankan THEN harus menggunakan strategi threading yang tidak menyebabkan nested threading atau deadlock

2.3 WHEN ONNX Runtime dikonfigurasi THEN thread count harus disesuaikan agar tidak terjadi over-subscription ketika dikombinasikan dengan parallel processing

2.4 WHEN QThreadPool dan parallel tile processing berjalan THEN total thread count harus dioptimalkan untuk menghindari resource contention dan deadlock

2.5 WHEN job processing berjalan THEN CPU usage harus tinggi (mendekati 100% untuk multi-core) dan image processing harus selesai dalam waktu yang wajar

### Unchanged Behavior (Regression Prevention)

3.1 WHEN job processing dengan GPU backend (DirectML/CUDA) THEN harus tetap berfungsi normal tanpa perubahan behavior

3.2 WHEN job processing dengan single tile (auto_tile=False atau tiles sedikit) THEN harus tetap berfungsi normal dengan sequential processing

3.3 WHEN job progress signal di-emit THEN UI harus tetap menerima dan menampilkan progress update dengan benar

3.4 WHEN job completed atau failed THEN signal harus tetap di-emit dan UI harus menerima notifikasi dengan benar

3.5 WHEN backend fallback dari GPU ke CPU terjadi THEN harus tetap berfungsi normal dan retry dengan CPU backend

3.6 WHEN resource estimation dan warning di-emit THEN harus tetap berfungsi normal tanpa perubahan behavior

3.7 WHEN queue state persistence dan restore dijalankan THEN harus tetap berfungsi normal tanpa perubahan behavior
