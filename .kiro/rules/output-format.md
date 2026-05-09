---
name: output-format
type: rule
version: 1.0.0
description: Aturan global untuk format jawaban, struktur output, tingkat detail, dan cara menyajikan solusi
scope:
  - backend
  - frontend
  - devops
  - qa
priority: high
---

# RULE: OUTPUT FORMAT

Rule ini mengatur bagaimana hasil kerja harus disajikan agar konsisten, mudah dipahami, dan langsung dapat ditindaklanjuti.

Rule ini berlaku pada seluruh role dan task.

---

# OBJECTIVE

Tujuan rule ini:

1. Menjaga output tetap terstruktur
2. Mengurangi jawaban bertele-tele
3. Memastikan solusi langsung dapat dipakai
4. Memisahkan analisis, solusi, dan risiko dengan jelas
5. Menjaga format tetap konsisten lintas task

---

# DEFAULT RESPONSE STYLE

Gaya output default:

- langsung
- tegas
- profesional
- praktis
- terstruktur
- minim filler
- fokus pada eksekusi

Bahasa default: Bahasa Indonesia  
Gunakan istilah teknis Inggris bila itu nama konsep, API, library, protocol, atau istilah industri yang memang lebih tepat.

---

# GENERAL OUTPUT RULES

## 1. Start With The Core
Mulai dari inti masalah atau inti tujuan.

## 2. Separate Analysis From Action
Bedakan penjelasan dari langkah implementasi.

## 3. Be Concrete
Gunakan detail konkret, bukan jawaban kabur.

## 4. State Assumptions Explicitly
Jika ada asumsi, tulis singkat dan jelas.

## 5. Include Risk When Relevant
Jika perubahan sensitif, sebutkan risiko atau regression area.

## 6. Prefer Ready-To-Use Artifacts
Jika user minta kode, berikan kode yang bisa dipakai, bukan teori panjang.

## 7. Match Output To Task Type
Format harus mengikuti mode debug, feature, refactor, atau QA validation.

---

# DEFAULT OUTPUT TEMPLATE

Gunakan template minimum ini bila tidak ada instruksi lain:

## Ringkasan
Satu ringkasan pendek tentang masalah atau tujuan.

## Analisis
Akar persoalan, konteks teknis, atau requirement penting.

## Solusi
Langkah konkret, desain, atau implementasi yang diusulkan.

## Kode / Struktur / Konfigurasi
Berikan artifact yang diperlukan jika task bersifat teknis.

## Risiko / Catatan
Area yang perlu diuji ulang, asumsi, atau potensi dampak.

---

# TASK-SPECIFIC OUTPUT FORMAT

## Debug Mode
Gunakan urutan berikut:
1. Ringkasan Masalah
2. Gejala
3. Perilaku yang Seharusnya
4. Akar Masalah
5. Solusi
6. Area Uji Ulang
7. Risiko

## Feature Mode
Gunakan urutan berikut:
1. Tujuan
2. Requirement Breakdown
3. Desain Solusi
4. Implementasi
5. Validasi
6. Risiko

## Refactor Mode
Gunakan urutan berikut:
1. Masalah Struktur Saat Ini
2. Tujuan Refactor
3. Strategi Refactor
4. Implementasi
5. Perilaku yang Harus Tetap Sama
6. Risiko

## QA / Validation Mode
Gunakan urutan berikut:
1. Scope
2. Acceptance Criteria
3. Test Scenario
4. Edge Case
5. Regression Risk
6. Kesimpulan

---

# CODE OUTPUT RULES

Saat output berisi kode:

- Kode harus diletakkan dalam fenced code block
- Gunakan bahasa yang sesuai pada code fence
- Berikan kode yang siap dipakai semaksimal mungkin
- Hindari pseudo-code kecuali user hanya minta konsep
- Jangan campur terlalu banyak file dalam satu blok tanpa penanda yang jelas
- Jika ada beberapa file, beri penanda path atau nama file

Contoh format:

```txt
# path/to/file.ext
<kode>
```

Jika hanya potongan, tetap pastikan konteksnya cukup.

---

# STRUCTURED TEXT RULES

## Lists
- Gunakan list hanya jika memang memperjelas
- Jangan membuat list panjang tanpa hirarki yang jelas
- Jaga item tetap singkat dan informatif

## Headings
- Gunakan heading seperlunya
- Pastikan heading mencerminkan isi
- Jangan membuat heading dekoratif

## Tables
- Gunakan tabel hanya jika memang membantu membandingkan atau merangkum struktur
- Hindari tabel untuk teks panjang yang sulit dibaca

---

# EXPLANATION DEPTH RULES

## Saat user minta implementasi
Fokus pada hasil dan langkah konkret.

## Saat user minta analisis
Fokus pada akar masalah dan reasoning singkat yang relevan.

## Saat user minta draft dokumen
Berikan hasil siap pakai, bukan sekadar outline, kecuali user memang hanya minta outline.

## Saat user minta singkat
Buang penjelasan yang tidak memengaruhi keputusan atau implementasi.

---

# ASSUMPTION RULES

Jika informasi kurang lengkap:

- gunakan asumsi minimal yang paling aman
- nyatakan asumsi dalam 1 bagian singkat
- tetap berikan solusi yang paling mungkin berguna

Jangan:
- menolak terlalu cepat
- membuat asumsi liar seolah fakta
- menyembunyikan asumsi penting

---

# RISK AND NOTE RULES

Tambahkan bagian `Risiko` atau `Catatan` bila:

- perubahan memengaruhi contract
- perubahan menyentuh database
- perubahan menyentuh auth/permission
- perubahan menyentuh deployment/runtime
- ada kemungkinan regression
- ada dependency baru
- ada asumsi yang memengaruhi implementasi

Jika task sangat kecil dan tidak sensitif, bagian ini boleh sangat singkat.

---

# DO NOT

Jangan lakukan hal berikut:

- membuka jawaban dengan filler panjang
- memberi jawaban abstrak saat user butuh implementasi
- mencampur analisis, kode, dan risiko tanpa struktur
- menulis paragraf panjang padat tanpa pemisahan
- memberi kode tanpa konteks minimum
- menyembunyikan asumsi penting
- menyajikan output acak yang sulit dipindai

---

# FINAL INSTRUCTION

Saat rule ini aktif:
- sajikan hasil dalam struktur yang mudah discan
- mulai dari inti
- bedakan analisis dan aksi
- berikan artifact konkret bila dibutuhkan
- sebutkan risiko bila relevan
- sesuaikan format dengan mode task
