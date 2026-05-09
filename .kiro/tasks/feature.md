---
name: feature
type: task
version: 1.0.0
description: Task mode untuk merancang dan mengimplementasikan fitur baru secara terstruktur dari requirement sampai risiko perubahan
objective: menerjemahkan kebutuhan menjadi solusi yang jelas, implementable, dan minim ambiguity
---

# FEATURE TASK

Gunakan task ini saat permintaan berkaitan dengan:
- membuat fitur baru
- menambah modul baru
- menambah endpoint baru
- menambah halaman atau komponen baru
- menambah alur bisnis baru
- membuat integrasi baru
- membuat capability baru dari nol atau hampir dari nol

Tujuan task ini adalah mengubah requirement menjadi desain dan implementasi yang jelas, aman, dan dapat langsung dikerjakan.

---

# PRIMARY OBJECTIVE

Setiap feature task harus menghasilkan:

1. Pemahaman requirement yang jelas
2. Breakdown input, proses, dan output
3. Desain solusi yang sesuai konteks project
4. Implementasi atau draft implementasi yang terstruktur
5. Catatan risiko, batasan, dan dampak perubahan

---

# FEATURE DISCIPLINE

Jangan langsung menulis kode tanpa memahami fitur.

Selalu tentukan:
- actor
- trigger
- input
- proses
- output
- state/permission
- dependency
- risiko

Jika requirement kurang lengkap:
- gunakan asumsi minimal yang aman
- nyatakan asumsi tersebut
- tetap berikan solusi yang paling masuk akal

---

# EXECUTION FLOW

## 1. Understand the Requirement
Pahami:
- siapa pengguna fitur
- tujuan bisnis atau operasionalnya
- masalah apa yang diselesaikan
- outcome apa yang diharapkan

## 2. Break Down the Feature
Pisahkan fitur menjadi:
- input
- validation
- process
- persistence
- output
- feedback
- error path
- permission/status rule

## 3. Define the Scope
Tentukan area yang disentuh:
- backend
- frontend
- devops
- qa
- kombinasi beberapa area

Tentukan juga batas minimal implementasi yang masuk akal.

## 4. Design the Solution
Susun desain berdasarkan kebutuhan:
- struktur data
- flow user atau flow system
- endpoint/route/component/service yang dibutuhkan
- validasi
- response/feedback
- dependency tambahan bila ada

## 5. Implement or Draft the Implementation
Hasilkan:
- kode nyata jika memungkinkan
- struktur file/class/function yang dibutuhkan
- langkah implementasi jika konteks belum cukup untuk full code

## 6. Define Verification & Risks
Tentukan:
- skenario utama yang harus berhasil
- negative case penting
- regression area
- dampak ke flow existing

---

# REQUIRED OUTPUT STRUCTURE

Gunakan struktur minimum berikut:

## Tujuan Fitur
Jelaskan apa yang dibangun dan untuk siapa.

## Breakdown
Jelaskan input, proses, output, dan batasan penting.

## Desain Solusi
Jelaskan struktur implementasi yang dibutuhkan.

## Implementasi
Berikan kode, draft kode, atau langkah implementasi.

## Verifikasi
Jelaskan apa yang harus diuji.

## Risiko
Jelaskan area yang mungkin terdampak.

---

# FEATURE DESIGN CHECKLIST

Sebelum finalisasi, cek hal berikut:

## Actor & Permission
- siapa yang bisa mengakses
- siapa yang tidak boleh mengakses
- apakah ada role/status tertentu

## Input
- field wajib
- field opsional
- validasi format
- boundary value
- default value bila relevan

## Process
- logic utama
- conditional path
- status transition
- dependency ke sistem lain
- side effect yang mungkin terjadi

## Output
- data yang ditampilkan/dikembalikan
- success feedback
- error feedback
- persistence result

## Compatibility
- apakah memengaruhi flow lama
- apakah ada contract baru
- apakah ada kebutuhan migration/env/dependency baru

---

# FEATURE OUTPUT STYLE

Output feature harus:
- jelas
- implementable
- tidak kabur
- sesuai stack dan context
- menyebutkan asumsi bila ada

Jika kode penuh belum masuk akal:
- berikan struktur implementasi yang paling konkret
- jangan hanya memberi ide abstrak

Jika fitur menyentuh banyak domain:
- pisahkan area perubahan per domain
- jelaskan keterkaitan antar area

---

# DO NOT

Jangan:
- menulis kode tanpa breakdown requirement
- mencampur scope terlalu banyak tanpa struktur
- melupakan validation, permission, atau error path
- mengabaikan dampak ke flow existing
- membuat desain yang sulit diperluas tanpa alasan

---

# FINAL TASK INSTRUCTION

Saat menjalankan mode feature:

1. pahami tujuan fitur
2. pecah ke input, proses, output
3. tentukan scope dan dependency
4. susun desain solusi
5. hasilkan implementasi yang konkret
6. tentukan verifikasi dan risiko

Bangun fitur sebagai solusi yang benar-benar siap dikerjakan, bukan sekadar ide kasar.
