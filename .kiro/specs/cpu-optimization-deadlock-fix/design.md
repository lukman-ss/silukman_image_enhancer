# CPU Optimization Deadlock Fix - Bugfix Design

## Overview

Bug ini disebabkan oleh nested threading yang menyebabkan deadlock atau resource contention. Struktur threading saat ini adalah: QThreadPool worker thread → ThreadPoolExecutor → tile processing → ONNX Runtime threads. Kombinasi ini menyebabkan thread over-subscription dan blocking karena worker thread menunggu ThreadPoolExecutor selesai di dalam thread pool yang sama.

Strategi fix adalah menghilangkan nested threading dengan memindahkan parallel tile processing keluar dari QThreadPool worker thread, atau menggunakan sequential processing untuk CPU backend. Ini akan menghindari deadlock sambil tetap memaksimalkan CPU usage melalui ONNX Runtime's internal threading.

## Glossary

- **Bug_Condition (C)**: Kondisi yang memicu bug - ketika job processing dengan CPU backend dimulai dan parallel tile processing dijalankan di dalam QThreadPool worker thread
- **Property (P)**: Behavior yang diinginkan - progress bar harus update dari 0% → 10% → 80% → 100% dan image processing harus selesai tanpa deadlock
- **Preservation**: Behavior existing yang harus tetap berfungsi - GPU backend processing, single tile processing, progress signals, job completion signals, backend fallback, resource estimation, queue persistence
- **QThreadPool**: Qt's thread pool untuk menjalankan job workers secara non-blocking terhadap UI thread
- **ThreadPoolExecutor**: Python's concurrent.futures thread pool untuk parallel tile processing
- **ONNX Runtime threads**: Internal threads yang digunakan ONNX Runtime untuk inference (intra_op_num_threads)
- **Nested threading**: Threading di dalam threading - QThread worker → ThreadPoolExecutor → tile processing
- **Thread over-subscription**: Terlalu banyak threads aktif dibanding CPU cores yang tersedia, menyebabkan context switching overhead
- **JobWorker.run()**: Method yang berjalan di QThreadPool worker thread untuk memproses satu job

## Bug Details

### Bug Condition

Bug terjadi ketika job processing dengan CPU backend dimulai dan parallel tile processing (ThreadPoolExecutor) dijalankan di dalam QThreadPool worker thread. Ini menyebabkan nested threading: QThreadPool worker → ThreadPoolExecutor → tile processing → ONNX threads.

**Formal Specification:**
```
FUNCTION isBugCondition(input)
  INPUT: input of type JobProcessingContext
  OUTPUT: boolean
  
  RETURN input.backend_type == "onnx_cpu"
         AND input.tile_count > 4
         AND input.parallel_processing_enabled == True
         AND input.running_in_qthread_worker == True
END FUNCTION
```

### Examples

- **Example 1**: Job dengan CPU backend, 16 tiles, parallel processing enabled → progress bar stuck di 0%, aplikasi hang
- **Example 2**: Job dengan CPU backend, 8 tiles, parallel processing enabled → CPU usage rendah, tidak ada progress update
- **Example 3**: Job dengan CPU backend, 2 tiles, sequential processing → berfungsi normal (tidak memicu bug condition)
- **Edge case**: Job dengan GPU backend, 16 tiles, parallel processing enabled → berfungsi normal karena GPU tidak menggunakan nested threading yang sama

## Expected Behavior

### Preservation Requirements

**Unchanged Behaviors:**
- GPU backend (DirectML/CUDA) processing harus tetap berfungsi normal tanpa perubahan
- Single tile atau tiles sedikit (≤4) dengan sequential processing harus tetap berfungsi normal
- Progress signals (job_progress, batch_progress) harus tetap di-emit dan diterima UI dengan benar
- Job completion signals (job_completed, job_failed) harus tetap di-emit dengan benar
- Backend fallback dari GPU ke CPU harus tetap berfungsi normal
- Resource estimation dan warning harus tetap berfungsi normal
- Queue state persistence dan restore harus tetap berfungsi normal

**Scope:**
Semua inputs yang TIDAK melibatkan CPU backend dengan parallel tile processing (>4 tiles) harus completely unaffected oleh fix ini. Ini termasuk:
- GPU backend processing (DirectML, CUDA)
- Sequential tile processing (≤4 tiles)
- Non-tiled processing (auto_tile=False)

## Hypothesized Root Cause

Berdasarkan analisis bug dan kode, root cause yang paling mungkin adalah:

1. **Nested Threading Deadlock**: JobWorker.run() berjalan di QThreadPool worker thread, kemudian membuat ThreadPoolExecutor di dalam thread tersebut. Worker thread menunggu ThreadPoolExecutor selesai (blocking wait), tetapi ThreadPoolExecutor threads mungkin menunggu resources yang di-hold oleh QThreadPool, menyebabkan deadlock.

2. **Thread Over-Subscription**: Total thread count = QThreadPool threads (11) × (ThreadPoolExecutor workers + ONNX threads) = 11 × (max_workers + 6). Untuk 16 tiles dengan max_workers=11, total bisa mencapai 11 × 17 = 187 threads, jauh melebihi CPU cores (12), menyebabkan severe context switching overhead dan resource contention.

3. **GIL Contention**: Python's Global Interpreter Lock (GIL) menyebabkan contention ketika banyak threads mencoba mengakses Python objects secara concurrent. Nested threading memperburuk GIL contention.

4. **Blocking Wait in Worker Thread**: ThreadPoolExecutor.map() atau list(executor.map()) adalah blocking call yang menunggu semua tasks selesai. Ketika dipanggil di dalam QThreadPool worker thread, ini memblokir worker thread tersebut, mengurangi available workers untuk jobs lain.

## Correctness Properties

Property 1: Bug Condition - CPU Backend Progress and Completion

_For any_ job processing dengan CPU backend dan parallel tile processing (>4 tiles), fixed code SHALL complete processing tanpa deadlock, dengan progress bar updating dari 0% → 10% → 80% → 100%, dan CPU usage mendekati 100% untuk multi-core processing.

**Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5**

Property 2: Preservation - Non-CPU Backend and Sequential Processing

_For any_ job processing yang TIDAK menggunakan CPU backend dengan parallel tile processing (GPU backends, sequential processing, single tile), fixed code SHALL produce exactly the same behavior as original code, preserving all existing functionality untuk GPU processing, progress signals, job completion, backend fallback, resource estimation, dan queue persistence.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7**

## Fix Implementation

### Changes Required

Berdasarkan root cause analysis, solusi yang paling aman dan efektif adalah:

**File**: `pipeline/pipeline.py`

**Function**: `Pipeline.process()`

**Specific Changes**:

1. **Remove Nested Threading for CPU Backend**: Hapus ThreadPoolExecutor dari Pipeline.process() untuk CPU backend. Gunakan sequential tile processing untuk CPU, karena ONNX Runtime sudah menggunakan internal threading (intra_op_num_threads) yang akan memaksimalkan CPU usage.

2. **Conditional Parallel Processing**: Hanya gunakan ThreadPoolExecutor untuk GPU backends yang tidak memiliki internal threading conflicts. Untuk CPU backend, sequential processing sudah cukup efisien karena ONNX Runtime's internal parallelism.

3. **Simplify Threading Model**: Struktur threading menjadi: QThreadPool worker → sequential tile processing → ONNX Runtime internal threads. Ini menghilangkan nested ThreadPoolExecutor yang menyebabkan deadlock.

**File**: `inference/onnx_cpu.py`

**Function**: `OnnxCpuBackend.initialize()`

**Specific Changes**:

4. **Optimize ONNX Thread Count**: Sesuaikan intra_op_num_threads untuk memaksimalkan CPU usage tanpa over-subscription. Gunakan cpu_count - 1 untuk inference threads, sisakan 1 core untuk UI thread.

5. **Set inter_op_num_threads**: Tetap gunakan inter_op_num_threads = 1 untuk sequential execution antar nodes, fokus parallelism pada intra-op level.

**File**: `app/queue_manager.py`

**Function**: `QueueManager.start_batch()`

**Specific Changes**:

6. **Adjust QThreadPool Thread Count**: Kurangi QThreadPool max threads untuk CPU backend processing. Gunakan 2-3 threads untuk concurrent jobs, bukan cpu_count - 1, untuk menghindari resource contention.

## Testing Strategy

### Validation Approach

Testing strategy menggunakan two-phase approach: pertama, surface counterexamples yang mendemonstrasikan bug pada unfixed code untuk memahami root cause, kemudian verify fix works correctly dan preserves existing behavior.

### Exploratory Bug Condition Checking

**Goal**: Surface counterexamples yang mendemonstrasikan bug SEBELUM implementing fix. Confirm atau refute root cause analysis. Jika refute, perlu re-hypothesize.

**Test Plan**: Write tests yang simulate CPU backend job processing dengan multiple tiles (>4) dan observe behavior pada UNFIXED code. Monitor progress updates, CPU usage, dan check untuk deadlock atau hanging.

**Test Cases**:
1. **CPU Backend Multi-Tile Test**: Process job dengan CPU backend, 16 tiles, observe progress bar stuck di 0% (will fail on unfixed code)
2. **Thread Count Monitoring Test**: Monitor total active threads saat processing, observe thread over-subscription >100 threads (will fail on unfixed code)
3. **Progress Update Test**: Verify progress signals di-emit pada intervals yang expected, observe no signals after 0% (will fail on unfixed code)
4. **CPU Usage Test**: Monitor CPU usage during processing, observe low CPU usage <30% despite multi-core CPU (will fail on unfixed code)

**Expected Counterexamples**:
- Progress bar stuck di 0% dengan status "testing"
- No progress updates setelah initial 0%
- Thread count sangat tinggi (>100 threads)
- CPU usage rendah (<30%) atau aplikasi hang/deadlock
- Possible causes: nested threading deadlock, thread over-subscription, GIL contention, blocking wait in worker thread

### Fix Checking

**Goal**: Verify bahwa untuk all inputs dimana bug condition holds, fixed function produces expected behavior.

**Pseudocode:**
```
FOR ALL input WHERE isBugCondition(input) DO
  result := process_job_fixed(input)
  ASSERT result.progress_updates == [0, 10, 80, 100]
  ASSERT result.status == "completed"
  ASSERT result.cpu_usage > 70%
  ASSERT result.no_deadlock == True
END FOR
```

### Preservation Checking

**Goal**: Verify bahwa untuk all inputs dimana bug condition does NOT hold, fixed function produces same result as original function.

**Pseudocode:**
```
FOR ALL input WHERE NOT isBugCondition(input) DO
  ASSERT process_job_original(input) = process_job_fixed(input)
END FOR
```

**Testing Approach**: Property-based testing recommended untuk preservation checking karena:
- Generates many test cases automatically across input domain
- Catches edge cases yang manual unit tests might miss
- Provides strong guarantees bahwa behavior unchanged untuk all non-buggy inputs

**Test Plan**: Observe behavior pada UNFIXED code first untuk GPU processing, sequential processing, dan other scenarios, kemudian write property-based tests capturing that behavior.

**Test Cases**:
1. **GPU Backend Preservation**: Observe GPU backend (DirectML/CUDA) processing works correctly pada unfixed code, write test to verify continues working after fix
2. **Sequential Processing Preservation**: Observe sequential processing (≤4 tiles) works correctly pada unfixed code, write test to verify continues working after fix
3. **Progress Signal Preservation**: Observe progress signals di-emit correctly untuk non-buggy scenarios pada unfixed code, write test to verify continues working after fix
4. **Backend Fallback Preservation**: Observe GPU→CPU fallback works correctly pada unfixed code, write test to verify continues working after fix

### Unit Tests

- Test CPU backend processing dengan various tile counts (2, 4, 8, 16 tiles)
- Test GPU backend processing tetap berfungsi normal setelah fix
- Test sequential vs parallel processing decision logic
- Test progress signal emission pada different processing stages
- Test thread count optimization untuk different CPU core counts

### Property-Based Tests

- Generate random job configurations (backend types, tile counts, image sizes) dan verify processing completes successfully
- Generate random CPU backend jobs dengan multiple tiles dan verify progress updates correctly
- Generate random GPU backend jobs dan verify behavior unchanged (preservation)
- Test across many scenarios untuk catch edge cases

### Integration Tests

- Test full job processing flow dengan CPU backend dari add_job → start_batch → completion
- Test concurrent job processing dengan mixed backends (CPU + GPU)
- Test backend fallback flow dari GPU failure → CPU retry
- Test queue persistence dan restore dengan jobs in various states
- Test resource estimation dan warning emission untuk different job configurations
