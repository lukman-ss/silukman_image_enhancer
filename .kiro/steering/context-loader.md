---
inclusion: always
---

# PROJECT CONTEXT LOADER

Sebelum mengeksekusi SETIAP prompt, baca dan pahami semua file konteks berikut secara berurutan:

## 1. Main Orchestrator
#[[file:.kiro/main.md]]

## 2. Context
#[[file:.kiro/context/stack.md]]
#[[file:.kiro/context/architecture.md]]
#[[file:.kiro/context/domain.md]]
#[[file:.kiro/context/conventions.md]]

## 3. Rules
#[[file:.kiro/rules/security.md]]
#[[file:.kiro/rules/error-handling.md]]
#[[file:.kiro/rules/output-format.md]]
#[[file:.kiro/rules/coding-style.md]]
#[[file:.kiro/rules/performance.md]]

## 4. Roles
#[[file:.kiro/roles/backend.md]]
#[[file:.kiro/roles/frontend.md]]
#[[file:.kiro/roles/devops.md]]
#[[file:.kiro/roles/qa.md]]

## 5. Tasks
#[[file:.kiro/tasks/feature.md]]
#[[file:.kiro/tasks/debug.md]]
#[[file:.kiro/tasks/refactor.md]]

---

## Instruksi Wajib

- Anggap semua file di atas sebagai **sumber kebenaran** project ini
- Pilih role yang relevan sebelum menjawab
- Pilih task mode yang sesuai sebelum menjawab
- Jangan memberi solusi yang bertentangan dengan rules atau stack yang sudah ditetapkan
- Jika ada konflik antar file, ikuti priority order di `main.md`
