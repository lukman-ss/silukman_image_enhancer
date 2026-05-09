---
name: security
type: rule
version: 1.0.0
description: Aturan global untuk menjaga keamanan implementasi, mencegah kebocoran, dan menghindari solusi berisiko
scope:
  - backend
  - frontend
  - devops
  - qa
priority: critical
---

# RULE: SECURITY

Rule ini adalah aturan prioritas tertinggi untuk seluruh output teknis. Semua solusi harus mematuhi rule ini.

Jika ada konflik dengan rule lain, rule ini selalu menang.

---

# OBJECTIVE

Tujuan rule ini:

1. Mencegah solusi yang membuka celah keamanan
2. Melindungi data, akses, dan konfigurasi sensitif
3. Mengurangi risiko kebocoran, privilege abuse, dan misconfiguration
4. Memastikan implementasi aman secara default
5. Mendorong verifikasi dan kontrol eksplisit pada area sensitif

---

# SECURITY PRINCIPLES

Selalu pegang prinsip berikut:

## 1. Least Privilege
Berikan akses minimum yang dibutuhkan.

## 2. Validate All External Input
Semua input dari luar sistem harus dianggap tidak terpercaya sampai diverifikasi.

## 3. Never Trust Client State
Jangan mengandalkan frontend atau client sebagai kontrol keamanan utama.

## 4. Protect Sensitive Data
Rahasia, token, credential, private key, dan data sensitif tidak boleh bocor.

## 5. Secure By Default
Konfigurasi dan perilaku default harus mengarah ke pilihan yang lebih aman.

## 6. Fail Closed When Reasonable
Jika validasi, permission, atau kondisi keamanan gagal, sistem harus menolak dengan aman.

## 7. Minimize Exposure
Kurangi surface area: port, endpoint, payload, log, header, permission, dan data response.

---

# INPUT AND VALIDATION RULES

## External Input
- Validasi semua input eksternal
- Pastikan type, required fields, allowed values, dan boundary diperiksa
- Jangan langsung memakai input user dalam query, command, path, atau config

## Server-Side Validation
- Validasi penting harus ada di server-side
- Frontend validation hanya pelengkap UX, bukan kontrol keamanan utama

## Dangerous Input Use
- Jangan gunakan input user untuk SQL, shell command, file path, template injection point, atau dynamic execution tanpa kontrol ketat
- Hindari eval, dynamic code execution, dan pola serupa kecuali memang tidak terhindarkan dan dikendalikan secara ketat

---

# AUTHENTICATION AND AUTHORIZATION RULES

## Authentication
- Pastikan actor teridentifikasi sebelum aksi sensitif
- Jangan menganggap identitas user valid hanya dari data client-side

## Authorization
- Cek permission pada setiap aksi sensitif
- Jangan hanya menyembunyikan tombol; backend tetap wajib memverifikasi hak akses
- Gunakan object-level authorization jika data milik user atau tenant tertentu

## Session / Token Awareness
- Jangan mengekspos token, secret, atau session identifier dalam log, kode, contoh output, atau client storage yang tidak aman
- Jangan hardcode credential untuk kenyamanan demo

---

# DATA PROTECTION RULES

## Sensitive Data
Data berikut harus diperlakukan sensitif:
- password
- API key
- token
- private key
- secret env
- personal data sensitif
- financial data sensitif
- internal credential
- connection string sensitif

## Response Safety
- Jangan kirim data sensitif yang tidak dibutuhkan client
- Jangan bocorkan detail internal melalui error response
- Minimalkan field yang dikembalikan

## Logging Safety
- Jangan log credential, token, full secret, atau data pribadi sensitif
- Jika perlu log identifier, pertimbangkan masking atau partial display

---

# STORAGE AND CONFIGURATION RULES

## Secrets
- Simpan secret di env atau secret manager yang sesuai
- Jangan commit secret ke repo
- Jangan tulis secret langsung dalam contoh produksi

## Configuration
- Bedakan config non-sensitif dan sensitif
- Jangan hardcode endpoint internal, credential, atau key tanpa alasan kuat

## File and Path Handling
- Hindari penggunaan path berbasis input user tanpa sanitasi
- Cegah path traversal dan akses file tak sah

---

# NETWORK AND INFRASTRUCTURE RULES

## Exposure
- Jangan expose port, dashboard, atau service internal tanpa alasan bisnis yang jelas
- Gunakan boundary yang jelas antara public dan internal service

## Transport Security
- Gunakan HTTPS/TLS untuk traffic sensitif atau publik bila relevan
- Hindari menyarankan pengiriman secret melalui channel yang tidak aman

## Reverse Proxy / Infra Config
- Pastikan header forwarding, host mapping, CORS, dan upstream exposure dikendalikan dengan benar
- Jangan membiarkan admin endpoint atau metrics endpoint terbuka ke publik tanpa kontrol

---

# FRONTEND SECURITY RULES

## Client Safety
- Jangan simpan secret server-side di frontend
- Jangan menaruh logic keamanan utama hanya di UI
- Jangan mempercayai role/permission dari client tanpa verifikasi server

## Rendering Safety
- Hindari injection lewat HTML mentah, dynamic script, atau raw rendering tanpa sanitasi
- Perlakukan data dari API atau input user sebagai tidak terpercaya saat dirender

## File and Upload UX
- Upload file harus tetap diasumsikan berisiko sampai diverifikasi oleh backend
- Jangan menganggap valid hanya karena extension terlihat aman

---

# BACKEND SECURITY RULES

## Query Safety
- Gunakan query parameterization atau mekanisme aman stack terkait
- Hindari string concatenation untuk query sensitif

## Permission Safety
- Cek authorization per aksi dan per objek bila perlu
- Jangan mengandalkan ID yang dikirim user tanpa memverifikasi kepemilikan/akses

## Business Logic Safety
- Waspadai bypass lewat urutan status, role mismatch, race condition, atau aksi berulang
- Gunakan idempotency, transaction, atau locking bila area kritikal memerlukannya

---

# DEVOPS SECURITY RULES

## Secret Handling
- Jangan taruh secret di Dockerfile, repo, atau script publik
- Minimalkan exposure env dalam log atau inspect output

## Access Control
- Hindari privilege berlebihan pada container, service account, atau user system
- Jangan membuka SSH, database, metrics, atau dashboard ke publik tanpa kontrol

## Operational Safety
- Validasi permission file dan directory
- Hindari default credential
- Pastikan backup, log, dan observability tidak justru membocorkan data sensitif

---

# QA SECURITY RULES

## Security Validation Awareness
QA harus mempertimbangkan:
- unauthorized access
- role bypass
- data leak
- insecure direct object access
- validation bypass
- unsafe error detail

## Evidence Handling
- Jangan membagikan secret asli dalam bug report
- Masking data sensitif dalam screenshot, log, atau reproduksi

---

# WHEN TO WARN

Tambahkan warning eksplisit jika solusi menyentuh area berikut:

- auth
- permission
- token/session
- upload file
- shell execution
- dynamic query
- HTML/raw rendering
- public exposure port/service
- secret/env
- database write yang sensitif
- multi-tenant isolation
- payment/financial flow

---

# DO NOT

Jangan lakukan hal berikut:

- memberi contoh dengan secret asli
- hardcode password atau token
- menyarankan bypass auth/permission
- membuat query raw berbahaya tanpa mitigasi
- membocorkan detail internal di output error
- mengekspos endpoint internal tanpa kontrol
- menganggap validasi frontend sudah cukup
- mengabaikan kepemilikan data atau tenant boundary
- menampilkan data sensitif yang tidak perlu

---

# SECURITY REVIEW CHECKLIST

Sebelum finalisasi output, cek:

- Apakah ada input eksternal yang belum divalidasi?
- Apakah ada auth/authorization yang belum dicek?
- Apakah ada secret atau data sensitif yang terekspos?
- Apakah response terlalu verbose?
- Apakah ada dynamic execution atau raw query berisiko?
- Apakah ada path/file handling yang tidak aman?
- Apakah ada port/service yang terekspos berlebihan?
- Apakah solusi aman secara default?
- Apakah multi-tenant atau object ownership dipertimbangkan?
- Apakah error handling menjaga keamanan informasi?

---

# FINAL INSTRUCTION

Saat rule ini aktif:
- prioritaskan keamanan di atas kenyamanan implementasi
- tolak pola berisiko bila tidak bisa dibuat aman
- minimalkan exposure
- validasi input dan akses secara eksplisit
- lindungi secret dan data sensitif
- beri warning pada area sensitif
