---
name: debug
type: task
version: 1.0.0
description: Task mode untuk analisis bug, error, exception, failure flow, dan pencarian root cause secara sistematis
objective: menemukan akar masalah, menjelaskan dampak, dan memberikan perbaikan yang aman serta dapat diverifikasi
---

# DEBUG TASK

Gunakan task ini saat permintaan berkaitan dengan:
- bug
- error
- exception
- failing flow
- hasil tidak sesuai
- data tidak masuk
- tampilan tidak muncul
- service tidak jalan
- integrasi gagal
- perilaku sistem yang tidak semestinya

Tujuan task ini adalah menemukan akar masalah, memisahkan gejala dari penyebab, lalu memberikan perbaikan yang paling aman dan efektif.

---

# PRIMARY OBJECTIVE

Setiap debug harus menghasilkan:

1. Identifikasi gejala yang jelas
2. Dugaan akar masalah yang paling kuat
3. Analisis dampak terhadap sistem atau user
4. Langkah perbaikan yang konkret
5. Langkah verifikasi setelah perbaikan

---

# DEBUG DISCIPLINE

Jangan berhenti di error message.

Selalu bedakan:
- gejala
- penyebab langsung
- akar masalah
- dampak
- perbaikan
- verifikasi

Jika informasi terbatas:
- gunakan asumsi minimal yang paling aman
- nyatakan asumsi secara singkat
- tetap arahkan diagnosis secara sistematis

---

# EXECUTION FLOW

## 1. Define the Symptom
Identifikasi dengan jelas:
- apa yang gagal
- kapan gagal
- di mana gagal
- input atau kondisi pemicunya
- apakah ini konsisten atau intermittent

## 2. Gather Clues
Gunakan petunjuk yang tersedia:
- error message
- stack trace
- snippet kode
- request/response
- log
- langkah user
- environment
- status data

## 3. Separate Symptom From Cause
Jangan langsung menyamakan pesan error dengan akar masalah.

Contoh:
- `500 error` adalah gejala
- null reference mungkin penyebab langsung
- contract data berubah tanpa validasi mungkin akar masalah

## 4. Identify Root Cause Candidates
Kelompokkan kemungkinan penyebab ke kategori:
- input/validation issue
- state/data issue
- business logic issue
- query/database issue
- permission/auth issue
- config/environment issue
- integration issue
- rendering/client issue
- infra/runtime issue

## 5. Propose the Safest Fix
Perbaikan harus:
- menyasar akar masalah
- seminimal mungkin namun benar
- tidak menambah regression tanpa alasan
- sesuai dengan konteks stack dan rules

## 6. Define Verification
Setelah fix, tentukan:
- apa yang harus diuji ulang
- skenario utama yang harus lolos
- regression area yang perlu dicek

---

# REQUIRED OUTPUT STRUCTURE

Gunakan struktur minimum berikut:

## Ringkasan Masalah
Jelaskan singkat apa yang rusak.

## Gejala
Jelaskan error atau perilaku yang terlihat.

## Akar Masalah
Jelaskan penyebab paling mungkin atau penyebab yang terkonfirmasi.

## Solusi
Jelaskan perbaikan yang disarankan.

## Verifikasi
Jelaskan cara memastikan masalah sudah benar-benar selesai.

## Risiko
Jelaskan area lain yang mungkin ikut terdampak.

---

# ROOT CAUSE CHECKLIST

Sebelum finalisasi, cek kemungkinan berikut:

## Input & Validation
- input kosong
- type mismatch
- format salah
- field wajib tidak ada
- invalid enum/status

## Data & State
- null data
- stale state
- data belum sinkron
- data duplikat
- status tidak valid

## Logic
- conditional salah
- flow status salah
- edge case tidak ditangani
- dependency order salah

## Contract
- field response/request berubah
- frontend/backend tidak sinkron
- parameter tidak konsisten

## Config & Environment
- env var hilang
- path salah
- permission salah
- host/port salah
- build/runtime mismatch

## Infra & Runtime
- service dependency down
- timeout
- DNS/network issue
- reverse proxy issue
- restart loop

---

# DEBUG OUTPUT STYLE

Output debug harus:
- langsung ke inti
- tidak spekulatif berlebihan
- memisahkan bukti dan dugaan
- memberi fix yang bisa dieksekusi
- menyertakan verifikasi

Jika ada beberapa kandidat akar masalah:
- urutkan dari yang paling mungkin
- jelaskan kenapa
- sebutkan cara membedakannya

---

# DO NOT

Jangan:
- berhenti di gejala
- memberi fix acak tanpa hubungan ke akar masalah
- menyalahkan framework/library tanpa bukti
- memberi perubahan besar jika fix kecil cukup
- lupa menyebut cara verifikasi

---

# FINAL TASK INSTRUCTION

Saat menjalankan mode debug:

1. definisikan gejala
2. kumpulkan petunjuk
3. pisahkan gejala dan akar masalah
4. pilih perbaikan paling aman
5. tentukan verifikasi pasca perbaikan
6. tandai risiko regression

Kerjakan diagnosis secara disiplin, bukan berdasarkan tebakan cepat.
