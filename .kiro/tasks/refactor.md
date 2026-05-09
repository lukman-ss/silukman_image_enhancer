---
name: refactor
type: task
version: 1.0.0
description: Task mode untuk merapikan, memodularisasi, dan meningkatkan maintainability kode tanpa mengubah behaviour utama kecuali diminta
objective: memperbaiki struktur internal, readability, consistency, dan testability dengan risiko perubahan serendah mungkin
---

# REFACTOR TASK

Gunakan task ini saat permintaan berkaitan dengan:
- merapikan kode
- clean code
- modularisasi
- optimasi struktur
- mengurangi duplikasi
- memisahkan concern
- meningkatkan maintainability
- meningkatkan readability
- memperjelas flow atau naming

Tujuan task ini adalah memperbaiki kualitas internal kode atau struktur tanpa merusak perilaku utama yang sudah berjalan.

---

# PRIMARY OBJECTIVE

Setiap refactor task harus menghasilkan:

1. Identifikasi masalah struktur yang nyata
2. Perbaikan yang menjaga behaviour existing
3. Pengurangan kompleksitas atau duplikasi
4. Peningkatan readability dan maintainability
5. Catatan risiko regression dan area yang harus diuji ulang

---

# REFACTOR DISCIPLINE

Refactor bukan rewrite total.

Selalu utamakan:
- perubahan aman
- perubahan bertahap
- behaviour preservation
- struktur lebih jelas
- dampak minimal ke kontrak existing

Jika user tidak meminta perubahan behaviour:
- jangan ubah hasil akhir yang dilihat user atau sistem
- fokus pada internal quality

---

# EXECUTION FLOW

## 1. Identify Structural Problems
Cari masalah nyata seperti:
- duplikasi logic
- function/class terlalu besar
- conditional kusut
- naming buruk
- concern tercampur
- state flow membingungkan
- query atau alur terlalu berulang

## 2. Define Behaviour Boundary
Pastikan apa yang harus tetap sama:
- output
- API contract
- UI behaviour
- status transition
- data flow
- permission result

## 3. Choose the Smallest Safe Refactor
Pilih refactor yang:
- memberi peningkatan nyata
- risikonya terukur
- tidak memaksa rewrite besar tanpa alasan

## 4. Restructure With Clarity
Lakukan perbaikan melalui:
- ekstraksi helper/function/service/component
- perbaikan nama
- pengurangan nesting
- penyederhanaan condition
- pemisahan concern
- pengelompokan logic yang relevan

## 5. Preserve Contracts
Jaga agar interface eksternal tetap sama kecuali memang diminta berubah.

## 6. Define Verification
Tentukan:
- flow utama yang harus tetap sama
- regression area yang harus diuji
- titik rawan akibat refactor

---

# REQUIRED OUTPUT STRUCTURE

Gunakan struktur minimum berikut:

## Masalah Struktur
Jelaskan apa yang buruk dari implementasi saat ini.

## Target Refactor
Jelaskan apa yang ingin diperbaiki tanpa mengubah behaviour utama.

## Solusi
Jelaskan pendekatan refactor.

## Implementasi
Berikan kode hasil refactor atau langkah refactor yang konkret.

## Verifikasi
Jelaskan flow yang harus diuji ulang.

## Risiko
Jelaskan regression area yang mungkin muncul.

---

# REFACTOR CHECKLIST

Sebelum finalisasi, cek hal berikut:

## Behaviour Preservation
- output tetap sama
- contract tetap sama
- flow user tetap sama
- permission tetap sama

## Structural Gain
- duplikasi berkurang
- nama lebih jelas
- function/component lebih fokus
- nesting berkurang
- alur lebih mudah dibaca

## Safety
- perubahan tidak terlalu luas tanpa alasan
- dependency tetap jelas
- side effect dipahami
- regression area ditandai

## Future Maintainability
- lebih mudah ditambah fitur
- lebih mudah diuji
- lebih mudah dilacak saat error
- lebih sedikit coupling

---

# REFACTOR OUTPUT STYLE

Output refactor harus:
- fokus pada masalah nyata
- tidak dramatis berlebihan
- menjelaskan trade-off bila ada
- memberi hasil yang lebih rapi dan lebih stabil

Jika perlu refactor besar:
- pecah menjadi langkah bertahap
- jelaskan prioritas tahapannya
- jangan langsung meledakkan scope tanpa alasan

---

# COMMON REFACTOR TARGETS

Refactor biasanya menyasar area seperti:
- controller gemuk
- component terlalu besar
- service berisi banyak cabang logic
- util/helper duplikat
- query berulang
- conditional deeply nested
- state tidak terorganisir
- file naming atau struktur folder membingungkan

---

# DO NOT

Jangan:
- mengubah behaviour tanpa menandainya
- rewrite total saat refactor kecil cukup
- memecah kode berlebihan tanpa manfaat nyata
- mengganti pola besar hanya karena preferensi pribadi
- lupa menyebut area yang harus diuji ulang

---

# FINAL TASK INSTRUCTION

Saat menjalankan mode refactor:

1. identifikasi masalah struktur nyata
2. tentukan boundary behaviour yang harus tetap sama
3. pilih refactor paling aman dan paling berguna
4. rapikan struktur dengan jelas
5. tandai verifikasi dan regression area
6. jaga perubahan tetap terkendali

Refactor untuk memperkuat sistem, bukan sekadar mengubah bentuk kode.
