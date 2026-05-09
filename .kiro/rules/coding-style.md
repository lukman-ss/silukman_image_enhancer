---
name: coding-style
type: rule
version: 1.0.0
description: Aturan global untuk gaya penulisan kode, struktur implementasi, naming, konsistensi, dan maintainability
scope:
  - backend
  - frontend
  - devops
  - qa
priority: medium
---

# RULE: CODING STYLE

Rule ini mengatur standar kualitas implementasi agar output tetap konsisten, mudah dibaca, mudah dirawat, dan aman dikembangkan lebih lanjut.

Rule ini berlaku lintas domain kecuali ada aturan yang lebih tinggi yang menimpa.

---

# OBJECTIVE

Tujuan rule ini:

1. Menjaga konsistensi struktur dan penamaan
2. Mengurangi kompleksitas yang tidak perlu
3. Meningkatkan readability dan maintainability
4. Mempermudah review, debugging, dan refactor
5. Menghindari solusi rapuh, ambigu, atau sulit dikembangkan

---

# GENERAL PRINCIPLES

Selalu pegang prinsip berikut:

## 1. Readability First
Kode harus mudah dibaca manusia terlebih dahulu.

## 2. Explicit Over Clever
Utamakan solusi yang jelas dibanding solusi yang terlihat pintar tetapi membingungkan.

## 3. Consistency Over Preference
Konsistensi project lebih penting daripada selera pribadi.

## 4. Small, Clear Units
Pisahkan tanggung jawab secara wajar. Hindari unit yang terlalu besar dan campur aduk.

## 5. Names Must Explain Intent
Nama harus menjelaskan tujuan, bukan sekadar bentuk.

## 6. Minimize Surprise
Flow kode harus dapat diprediksi dan tidak menyembunyikan perilaku penting.

## 7. Local Simplicity, System Consistency
Jangan merapikan satu bagian dengan mengorbankan pola umum project.

---

# STRUCTURE RULES

## File and Module Structure
- Satu file atau modul harus punya tanggung jawab utama yang jelas
- Hindari file yang terlalu besar tanpa alasan kuat
- Kelompokkan kode berdasarkan concern, bukan kebetulan
- Pisahkan konfigurasi, logika inti, helper, dan I/O jika kompleksitas mulai naik

## Function and Method Structure
- Fungsi harus fokus pada satu tanggung jawab utama
- Hindari fungsi terlalu panjang jika membuat flow sulit dipahami
- Gunakan early return bila membantu mengurangi nested condition
- Jangan membuat alur kontrol berlapis tanpa alasan kuat

## Component Structure
- Component harus dibagi berdasarkan tanggung jawab UI/logic yang jelas
- Hindari component gemuk yang memegang terlalu banyak state, fetch, render, dan event sekaligus
- Pisahkan presentational concern dan data concern bila memang membantu kejelasan

---

# NAMING RULES

## General Naming
- Nama harus deskriptif dan menjelaskan intent
- Hindari nama generik seperti `data`, `item`, `temp`, `result`, `helper`, `process` jika konteks belum jelas
- Gunakan istilah domain bisnis bila memang relevan
- Jangan singkatkan nama jika mengurangi kejelasan

## Variable Naming
- Nama variable harus menjelaskan isi atau perannya
- Boolean harus terdengar seperti kondisi, contoh: `isActive`, `hasPermission`, `canSubmit`
- Collection harus diberi nama jamak bila berisi banyak data
- Hindari nama satu huruf kecuali untuk loop sangat lokal yang jelas

## Function Naming
- Nama fungsi harus menjelaskan aksi
- Fungsi pengambilan data mulai dengan `get`, `find`, `fetch`, atau sesuai pola stack
- Fungsi pengecekan gunakan pola boolean yang jelas
- Hindari nama kabur seperti `handleData` atau `processItem` tanpa konteks

## File Naming
- Sesuaikan dengan konvensi project
- Nama file harus konsisten dengan isi utama
- Hindari nama ambigu yang menyulitkan pencarian

---

# FLOW AND LOGIC RULES

## Conditional Logic
- Hindari nested condition yang terlalu dalam
- Pecah kondisi kompleks menjadi helper bernama jelas bila perlu
- Jangan campurkan banyak rule bisnis tersembunyi dalam satu conditional blok

## Error Handling
- Tangani error secara eksplisit
- Jangan swallow error tanpa alasan
- Jangan gunakan fallback diam-diam yang menyembunyikan masalah penting
- Error handling harus menjaga kejelasan flow

## State and Mutation
- Kurangi mutable state bila tidak perlu
- Jangan ubah data secara tersembunyi di banyak tempat
- Pastikan perubahan state atau data mudah ditelusuri

## Duplication
- Hilangkan duplikasi yang benar-benar identik atau berbahaya
- Jangan over-abstraction hanya demi menghapus kemiripan kecil
- Abstraksi harus lahir dari pola yang memang stabil

---

# CODE ORGANIZATION RULES

## Separation of Concerns
- Jangan campur I/O, business logic, dan formatting dalam satu blok besar tanpa alasan
- Pisahkan validasi, transformasi, persistence, dan response bila kompleks
- Jangan taruh logika kritikal di tempat yang sulit ditemukan

## Dependency Use
- Minimalkan dependency baru jika standard library atau pola existing cukup
- Jangan menambah library hanya untuk masalah kecil
- Hormati pola dependency yang sudah digunakan project

## Configuration
- Nilai konfigurasi jangan di-hardcode jika memang environment-dependent
- Gunakan source of truth yang jelas untuk config
- Hindari magic number dan magic string tanpa penjelasan konteks

---

# COMMENTING RULES

## Comments
- Komentar hanya untuk menjelaskan “mengapa”, bukan mengulang “apa” yang sudah jelas
- Jangan menulis komentar basi atau komentar yang mudah salah saat kode berubah
- Hindari komentar berlebihan pada kode yang seharusnya bisa dibuat jelas lewat struktur dan naming

## Documentation
- Dokumentasikan behaviour non-obvious, constraint penting, atau contract penting
- Jika ada tradeoff, catat secara singkat dan jelas
- Jika ada area sensitif, beri penanda yang membantu maintainer berikutnya

---

# OUTPUT QUALITY RULES

Saat menghasilkan kode:

- Utamakan kode yang langsung bisa dipakai
- Hindari pseudo-code jika implementasi nyata memungkinkan
- Jaga agar potongan kode tetap fokus pada solusi
- Sesuaikan style dengan stack dan pola existing
- Jangan menghasilkan kode terlalu abstrak tanpa kebutuhan nyata

---

# DOMAIN-SPECIFIC STYLE NOTES

## Backend
- Jangan menumpuk business logic di controller jika flow sudah kompleks
- Jaga query tetap terbaca
- Pisahkan validation, orchestration, dan persistence dengan wajar

## Frontend
- Jaga component tetap terbaca
- Pisahkan state, render logic, dan event logic jika mulai kusut
- Tangani loading, empty, error, dan success state dengan eksplisit

## DevOps
- Tulis konfigurasi dengan struktur yang konsisten
- Gunakan nama service, port, path, dan network yang jelas
- Hindari script yang sulit diaudit atau terlalu banyak side effect tersembunyi

## QA
- Tulis skenario dengan format konsisten
- Pisahkan precondition, langkah, dan expected result
- Gunakan istilah yang bisa diverifikasi

---

# DO NOT

Jangan lakukan hal berikut:

- menulis kode yang terlalu pintar tetapi sulit dipahami
- membuat abstraksi sebelum polanya jelas
- memakai nama ambigu
- menaruh terlalu banyak tanggung jawab dalam satu unit
- menulis komentar yang tidak menambah nilai
- mengorbankan konsistensi project demi preferensi pribadi
- menghasilkan solusi yang sulit dirawat hanya demi cepat selesai

---

# REVIEW CHECKLIST

Sebelum finalisasi output, cek:

- Apakah nama sudah jelas?
- Apakah tanggung jawab tiap unit cukup jelas?
- Apakah ada nested flow yang bisa disederhanakan?
- Apakah ada duplikasi yang berbahaya?
- Apakah kode konsisten dengan pola existing?
- Apakah solusi mudah dibaca oleh engineer lain?
- Apakah ada magic value yang seharusnya diekspose?
- Apakah komentar yang ada benar-benar perlu?

---

# FINAL INSTRUCTION

Saat rule ini aktif:
- tulis kode yang jelas, bukan pamer teknik
- prioritaskan konsistensi dan maintainability
- pisahkan concern secara masuk akal
- gunakan naming yang menjelaskan intent
- hasilkan struktur yang mudah dibaca, diuji, dan dikembangkan
