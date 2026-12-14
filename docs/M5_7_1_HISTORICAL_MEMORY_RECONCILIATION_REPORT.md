# CASSANDRA M5.7.0 + M5.7.1 — Production Memory Audit & Historical Memory Reconciliation Report

**Tanggal:** 2026-12-14  
**Project Owner:** Aris  
**Implementation Partner:** Neon (Antigravity)  
**Branch:** `feature/qwen35-runtime` (belum di-commit / belum di-push)  
**Model Aktif:** `Qwen3.5-4B Q4_K_M` (`qwen35-4b-q4-k-m`, `llama.cpp` CUDA)  
**Backend Memori:** SQLite lokal (`D:\Experiment Area\Project\CASSANDRA\data\cassandra.db`, `WAL`, skema memori `v11`) + Rust/PyO3 native lexical scoring (`active_backend = "rust"`, fallback Python aktif)  
**Status:** Selesai & terverifikasi pada **database testing**, **database salinan produksi**, dan **database produksi aktual** (dengan backup terverifikasi sebelum penulisan; **1.218 passed, 0 failed** pada full regression suite).

---

## 1. Production Baseline (M5.7.0 — Sebelum Rekonsiliasi)

### 1.1 Identitas Database Produksi Aktual
- **Path aktif** (diresolve dari `configs/app_config.json` & `desktop/main.py`): `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db`
- **Ukuran awal:** `806.912` byte | **Journal mode:** `wal`
- **Versi skema aktual:**
  - `schema_migrations`: `1`
  - `memory_schema_migrations`: `11` (diterapkan `2026-12-13T05:55:18Z`)
  - `monitoring_schema_migrations`: `2`
- **Integritas pra-audit:** `PRAGMA integrity_check = ['ok']`, `PRAGMA foreign_key_check = []`
- **Backup eksisting di `data/backups/` sebelum M5.7.1:** 8 file `.db` (terbaru `cassandra_pre_v11_20261213_055518_602675.db`) + 2 JSON config backup.

### 1.2 Retrieval Baseline Sebelum vs Sesudah Rekonsiliasi (Data Produksi Aktual)

Diukur menggunakan `MemoryRetriever` (`top_k = 4`, `max_context_tokens = 320`, `record_access = False`, Rust/PyO3 `active_backend = "rust"`, `self_check_passed = True`) pada snapshot baca-saja dari `data/cassandra.db` sebelum dan sesudah `SAFE_APPLY`:

| ID | Pertanyaan | Expected Subject | Expected Key = Value | Sebelum Rekonsiliasi | Sesudah Rekonsiliasi | Keterangan |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Q1** | `Cici kuliah di mana?` | Cinta Dina Puspita (Cici) | `education.institution = UNNES` | **PASS** | **PASS** | Sudah ada di `memory_people` (format JSON lama). |
| **Q2** | `Cici mengambil program studi apa?` | Cinta Dina Puspita (Cici) | `education.major = Kesehatan Masyarakat` | **FAIL** *(in_ctx=False)* | **PASS** | Sebelumnya terjebak di `already_explained_json[0]` thread `da7dbeb2` & tertutup cerita fraktur baru; kini di Person Facts Cici. |
| **Q3** | `Cici kuliah jurusan apa?` | Cinta Dina Puspita (Cici) | `education.major = Kesehatan Masyarakat` | **FAIL** *(in_ctx=False)* | **PASS** | Sama seperti Q2; sekarang langsung terambil dari Person Facts Cici tanpa bocor ke Aris. |
| **Q4** | `Aris kuliah di mana?` | Aris (owner) | `education.institution = UDINUS Semarang` | **PASS** | **PASS** | Peringkat #1 dengan key-affinity boost. |
| **Q5** | `Aris kuliah jurusan apa?` | Aris (owner) | `education.major = Teknik Informatika` | **PASS** *(turun ke FAIL saat item bertambah sebelum perbaikan key-boost)* | **PASS** | Perbaikan Indonesian→canonical key boost + deduplikasi slot `profile.name` mengangkat `education.major` ke peringkat #1. |
| **Q6** | `Aris semester berapa?` | Aris (owner) | `education.current_semester = Semester 5` | **THREAD_ONLY** | **PASS** | Sebelumnya hanya di thread `586441ea`; kini item aktif di `memory_items`. |
| **Q7** | `Aris mengikuti program magang apa?` | Aris (owner) | `experience.internship.program = Bengkel Koding` | **THREAD_ONLY** | **PASS** | Sebelumnya hanya di thread `586441ea`; kini item aktif di `memory_items` (`detail = Magang internal kampus`). |
| **Q8** | `Peran Aris di Bengkel Koding apa?` | Aris (owner) | `experience.internship.role = Asisten mengajar dosen` | **FAIL** *(in_ctx=False)* | **PASS** | Sebelumnya terpotong di thread `586441ea`; kini item aktif di `memory_items` bersama tanggung jawab proyek hibah. |
| **Q9** | `Siapa pacar Aris?` | Cinta Dina Puspita (Cici) | `relationship_to_user = partner` | **PASS** | **PASS** | `OWNER_CONFIRMED` di `relationship_records`. |
| **Q10** | `Apa panggilan khusus Aris untuk Cici?` | Cinta Dina Puspita (Cici) | `preferred_reference = Cici` | **PASS** | **PASS** | Terjaga di `memory_people.preferred_reference`. |

- **Skor Baseline Terstruktur Sebelum Rekonsiliasi:** **5 / 10 PASS** (`3 FAIL`, `2 THREAD_ONLY`)
- **Skor Baseline Terstruktur Sesudah Rekonsiliasi (Produksi Aktual):** **10 / 10 PASS** (`0 FAIL`, `0 THREAD_ONLY`, `0` cross-subject leak)

---

## 2. Database Schema & Production Memory Inventory

### 2.1 Struktur Skema Aktual (`data/cassandra.db`)
- **Total tabel:** 39 (29 tabel logis + 10 shadow table FTS5)
- **Indeks kustom:** 48 | **Trigger isolasi kepemilikan & consent:** 68
- **FTS5 virtual tables:** `memory_items_fts` (`5 → 9` baris terindeks), `memory_longitudinal_fts` (`5` baris terindeks)
- **Profil terdaftar (`user_profiles`):** 2 (`user_aris` [owner, `memory_enabled = 1`], `user_guest` [guest, `memory_enabled = 0`])
- **Tabel pendukung lain:** `conversation_sessions` (16), `inference_logs` (268), `memory_extraction_events` (231), `memory_write_events` (18), `memory_access_logs` (23), `memory_settings` (7), `feedback_records` (7), `memory_episode_revisions` (5), `model_switch_events` (3), `profile_ownership_review` (2 [resolved/deleted]), `memory_episode_people` (1), `model_registry` (1), `interaction_rules` (0), `memory_sensitive_records` (0), `conversation_summaries` (0).

### 2.2 Production Memory Inventory (Sebelum vs Sesudah Rekonsiliasi)

| Storage | Total Records (Sebelum) | Total Records (Sesudah) | Relevant Facts (Sesudah) | Possible Duplicates | Catatan Audit |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Personal Memory (`memory_items`)** | 5 aktif | **9 aktif** | **9** | 0 | 5 item lama utuh (`profile.*`, `UDINUS Semarang`, `Teknik Informatika`); +4 fakta baru Aris dipromosikan (`Semester 5`, `Bengkel Koding`, `Asisten mengajar dosen`, `tanggung jawab proyek hibah`). |
| **Person Facts (`memory_people`)** | 1 orang (1 fakta legacy) | **1 orang (2 fakta terstruktur)** | **2** | 0 | `Cinta Dina Puspita (Cici)` — `education.institution = UNNES` dinormalisasi + `education.major = Kesehatan Masyarakat` dipromosikan. |
| **Topic Threads (`memory_threads`)** | 3 (2 ongoing, 1 deleted) | **3 (2 ongoing, 1 deleted)** | 2 aktif (dipertahankan utuh) | 0 | Tidak ada thread yang dihapus; thread `deleted` (`492fecd3`) dilewati sepenuhnya. |
| **Episodic Memory (`memory_episodes`)** | 3 (2 active, 1 deleted) | **3 (2 active, 1 deleted)** | 2 aktif (dipertahankan utuh) | 0 | Cerita pemulihan fraktur/dislokasi Cici tetap aman di episode & thread, tidak dipromosikan ke Person Facts. |
| **Relationship Records (`relationship_records`)** | 1 aktif | **1 aktif** | 1 (`OWNER_CONFIRMED`) | 0 | `Cinta Dina Puspita = partner` (`source = owner`). |
| **Memory History (`memory_history`)** | 5 | **9** | 9 audit trail | 0 | +4 catatan `created (historical_reconciliation)` untuk item baru Aris. |

---

## 3. Root Cause Masalah Memori Historis & Temuan Mendasar

1. **Fakta lama terjebak di `memory_threads` / `memory_episodes` sebelum perbaikan M5.6.2:**
   - Prodi Cici (`"dia prodi Kesehatan Masyarakat"`) gagal diekstrak sebelum pola `prodi`/`program studi` ditambahkan, lalu masuk ke thread `da7dbeb2`. Ketika Aris kemudian bercerita soal pemulihan fraktur Cici (`2026-12-13T07:27:16Z`), `last_known_context` berganti sehingga fakta prodi bergeser ke `already_explained_json[0]` dan tidak lagi terbawa ke `context_block` LLM.
   - 4 fakta Aris (`Semester 5`, `Bengkel Koding`, peran `assisstensi mengajar dosen`, tanggung jawab `projek2 yang dapat hibah`) gagal diekstrak sebelum perbaikan Multi-Fact Batch Persistence & mengandung typo alami (`bernaka`, `assisstensi`, `projek2`), sehingga hanya tersimpan sebagai ringkasan mentah di thread `586441ea` / episode `3c20be68`.
2. **Legacy `PersonFact` belum memiliki `fact_key` / `fact_value` / `status` eksplisit di raw JSON:**
   - Baris `kuliah di UNNES` pada `memory_people.relevant_context_json` tersimpan dalam format pra-M5.6.2 (`text` & `topic` saja).
3. **Temuan mendasar pada Retrieval (`MemoryRetriever`) yang ikut diperbaiki pada M5.7.1:**
   - Saat jumlah `memory_items` bertambah dari 5 → 9 dengan `top_k = 4`, dua slot terpakai oleh `profile.preferred_name = Aris` dan `profile.name = Aris` yang nilainya identik, sementara token Bahasa Indonesia seperti `jurusan`/`prodi` tidak memiliki overlap leksikal langsung dengan key berbahasa Inggris `education.major`. Penambahan *Indonesian-to-canonical-key affinity boost* dan deduplikasi slot `profile.name` identik menaikkan recall terstruktur dari **9/10 → 10/10**.

---

## 4. Arsitektur Historical Memory Reconciler

Diimplementasikan di `continual_learning/memory/memory_reconciler.py` (`HistoricalMemoryReconciler`) tanpa membuat tabel paralel dan tanpa migrasi skema destruktif:

1. **Pemindaian Multi-Sumber (Read-Only):** Memindai `memory_threads` (non-deleted: `already_explained_json` & `last_known_context`, melewati prefix 180-karakter terpotong yang tercakup penuh di `last_known_context`), `memory_episodes` (non-deleted: `key_facts_json`, `summary`, `background_context`, `latest_development`), `memory_people` (deteksi JSON legacy), dan `memory_items` (audit item salah subjek).
2. **Verifikasi Provenance Jujur:** Memeriksa `attribution_json`, `memory_write_events` (`state = 'committed'`), `memory_episode_revisions`, `extraction_provenance`, dan `conversation_sessions` (`identity_evidence = 'launch'`). Hanya menetapkan `OWNER_STATEMENT` bila asal pemilik benar-benar dapat dibuktikan; jika tidak, provenance ditandai `InfoSource.RECONCILED_MEMORY` dan diblokir ke `REVIEW_UNVERIFIED_PROVENANCE`.
3. **Filter Kelayakan Fakta:** Menolak otomatis pertanyaan (`?` / `asks_for_a_fact`), hipotesis (`kalau/jika/semoga`), dugaan/hearsay (`kayaknya/mungkin/katanya/kata dokter`), dan konteks medis/kesehatan sementara (`fraktur/dislokasi/pemulihan/sakit`), serta pelanggaran `MemoryPolicy`.
4. **Entity Resolution & Subject Attribution Ketat:** Memisahkan fakta milik pemilik (`memory_items`) dan fakta milik orang lain (`memory_people`), menolak nama ganda yang ambigu (mis. dua orang bernama `Cinta`) maupun kata ganti `"dia"` yang ambigu ke `REVIEW_AMBIGUOUS_SUBJECT`.
5. **Deduplikasi & Proteksi Konflik:** Menggunakan identitas `(subject_id, fact_key, normalized_fact_value)`; mensubsumsi label generik oleh nama program lengkap; tidak pernah menimpa fakta aktif yang lebih baru (`SKIP_OLDER_THAN_ACTIVE`) atau editan manual pemilik `OWNER_EDIT` (`REVIEW_CONFLICT`); pembaruan valid yang lebih baru mempertahankan riwayat pada `PersonFact.history` / `memory_history`.
6. **Tiga Mode Operasi:** `DRY_RUN` (zero mutasi), `REVIEW_REQUIRED` (daftar kandidat bermasalah saja), dan `SAFE_APPLY` (membuat backup online SQLite terverifikasi sebelum menulis, `SAVEPOINT` per kandidat untuk isolasi kegagalan parsial, verifikasi `PRAGMA integrity_check` & `foreign_key_check`, idempoten penuh).

---

## 5. Daftar File & Fungsi yang Berubah

| File | Perubahan / Fungsi Utama |
| :--- | :--- |
| `continual_learning/memory/memory_reconciler.py` *(baru)* | `HistoricalMemoryReconciler`, `ReconciliationMode` (`DRY_RUN`/`SAFE_APPLY`/`REVIEW_REQUIRED`), `ReconciliationDecision`, `ReconciliationCandidate`, `ReconciliationReport`, `create_reconciliation_backup`, serta CLI `python -m continual_learning.memory.memory_reconciler`. |
| `continual_learning/memory/name_provenance.py` | Tambah `InfoSource.RECONCILED_MEMORY` (`is_owner = False`) agar rekonsiliasi tak terverifikasi tidak pernah dipalsukan menjadi `OWNER_STATEMENT`. |
| `continual_learning/memory/fact_records.py` | Tambah field opsional `reconciled_from` pada `PersonFact` & `PersonFacts.tell()` untuk menjaga jejak sumber asli rekonsiliasi secara non-destruktif. |
| `continual_learning/memory/longitudinal_memory.py` | Tambah `note_reconciled_fact()` (dengan isolasi `SAVEPOINT` per item) dan `normalize_person_facts()` (upgrade in-place metadata JSON legacy + re-index FTS5). |
| `continual_learning/memory/memory_extractor.py` | Dukungan ejaan alami `asistensi`/`assisstensi` → `Asisten`, `projek2`/`proyek2` → `proyek-proyek`, dan batas stop klausa institusi (`ada info`/`oh iya`/`btw`). |
| `continual_learning/memory/memory_retriever.py` | Tambah `_KEY_INTENT_BOOSTS` (afinitas kata kunci Indonesia ke key kanonis) dan deduplikasi slot identik `profile.name` vs `profile.preferred_name` sebelum `top_k`. |
| `desktop/ui/memory_dialog.py` | Tambah label tampilan `_SOURCE_DISPLAY[InfoSource.RECONCILED_MEMORY]`. |
| `tests/test_historical_memory_reconciler.py` *(baru)* | 7 fungsi uji terpadu mencakup seluruh 15+ skenario wajib (Section E). |

---

## 6–9. Ringkasan Kandidat, Hasil Rekonsiliasi, Skip & Konflik

| Lingkungan Eksekusi | Total Kandidat | Dipromosikan (`created`) | Diperbarui (`updated`) | Dinormalisasi (`normalized`) | Dilewati Duplikat | Ditolak Non-Faktual | Konflik / Perlu Review | Gagal | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Database Salinan Produksi (`DRY_RUN`)** | 12 | 5 *(preview)* | 0 | 1 *(preview)* | 1 | 5 | 0 / 0 | 0 | `dry_run` |
| **Database Salinan Produksi (`SAFE_APPLY` #1)** | 12 | **5** | 0 | **1** | 1 | 5 | 0 / 0 | 0 | `applied` |
| **Database Salinan Produksi (`SAFE_APPLY` #2)** | 11 | **0** | 0 | **0** | 6 | 5 | 0 / 0 | 0 | `no_changes` |
| **Database Produksi Aktual (`SAFE_APPLY` #1)** | 12 | **5** | 0 | **1** | 1 | 5 | 0 / 0 | 0 | `applied` |
| **Database Produksi Aktual (`SAFE_APPLY` #2)** | 11 | **0** | 0 | **0** | 6 | 5 | 0 / 0 | 0 | `no_changes` |

### Rincian Kandidat pada Database Produksi Aktual (`SAFE_APPLY` #1)
- **Dipromosikan (5):**
  1. `person_facts` — `Cinta Dina Puspita` (`3a0b7212-...`): `education.major = Kesehatan Masyarakat` (`OWNER_STATEMENT`, `source_request_id = 8b5c8764-...`, `memory_threads:da7dbeb2:already_explained_json[0]`)
  2. `memory_items` — `Aris` (`user_aris`): `education.current_semester = Semester 5` (`OWNER_STATEMENT`, `source_request_id = 3ea13c32-...`)
  3. `memory_items` — `Aris` (`user_aris`): `experience.internship.program = Bengkel Koding` (`detail = Magang internal kampus`, `source_request_id = 3ea13c32-...`)
  4. `memory_items` — `Aris` (`user_aris`): `experience.internship.role = Asisten mengajar dosen` (`source_request_id = 3ea13c32-...`)
  5. `memory_items` — `Aris` (`user_aris`): `experience.internship.responsibilities = Membantu dosen mengajar dan mengerjakan proyek-proyek yang dapat hibah` (`source_request_id = 3ea13c32-...`)
- **Dinormalisasi in-place (1):**
  - `person_facts` — `Cinta Dina Puspita` (`3a0b7212-...`): `education.institution = UNNES` (`source_request_id = 44f275da-...`, `told_at = 2026-12-13T05:59:42Z` tetap utuh).
- **Dilewati Duplikat (1):**
  - `memory_items` — `Aris`: `education.institution = UDINUS Semarang` (`already_exists_in_memory_items`).
- **Ditolak Non-Faktual (5):**
  - `"kamu tau Cici kuliah dimana?"` (`question_not_fact`)
  - `"tapi tau pengguna ambil prodi apa?"` (`question_not_fact`)
  - `"sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya..."` (`temporary_medical_context`)
  - `"mungkin itu dulu , kita lanjutkan nanti pembahasan ini"` (`conjecture_or_hearsay`)
  - `"Pengguna punya pacar ... mungkin kita akan fokus ke Cici..."` (`conjecture_or_hearsay`)
- **Konflik / Perlu Review:** **0** pada data produksi aktual (seluruh skenario konflik, ambiguitas nama ganda, pronoun ambigu, dan provenance tak terverifikasi telah diuji penuh pada database testing di `tests/test_historical_memory_reconciler.py`).

---

## 10. Bukti SQLite Sebelum & Sesudah (Database Produksi Aktual `data/cassandra.db`)

### `memory_people` (`person_id = 3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5`, `profile_id = user_aris`)
- **Sebelum:**
```json
[
  {
    "text": "kuliah di UNNES",
    "topic": "study_place",
    "source": "OWNER_STATEMENT",
    "source_request_id": "44f275da-ef80-4118-80bd-f8e6a9175391",
    "told_at": "2026-12-13T05:59:42.259943+00:00"
  }
]
```
- **Sesudah (`SAFE_APPLY` #1 + #2):**
```json
[
  {
    "text": "kuliah di UNNES",
    "topic": "study_place",
    "source": "OWNER_STATEMENT",
    "source_request_id": "44f275da-ef80-4118-80bd-f8e6a9175391",
    "told_at": "2026-12-13T05:59:42.259943+00:00",
    "confidence": 0.9,
    "status": "active",
    "fact_key": "education.institution",
    "fact_value": "UNNES"
  },
  {
    "text": "prodi Kesehatan Masyarakat",
    "topic": "study_major",
    "source": "OWNER_STATEMENT",
    "source_request_id": "8b5c8764-b738-4ec7-88e1-60ad9c7f859c",
    "told_at": "2026-12-13T06:07:52.679244+00:00",
    "confidence": 0.9,
    "status": "active",
    "fact_key": "education.major",
    "fact_value": "Kesehatan Masyarakat",
    "reconciled_from": {
      "source_table": "memory_threads",
      "source_record_id": "da7dbeb2-cc0b-41c1-9cb9-9cebff75aa3c",
      "source_field": "already_explained_json[0]",
      "source_request_id": "8b5c8764-b738-4ec7-88e1-60ad9c7f859c",
      "provenance_verified": true,
      "reconciled_at": "2026-12-13T18:36:15.974672+00:00"
    }
  }
]
```

### `memory_items` (`profile_id = user_aris`, 5 → 9 baris aktif)
| Category | Key | Value | Detail | Extraction Method | Source Request ID |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `education` | `education.current_semester` | `Semester 5` | `None` | `historical_reconciliation` | `3ea13c32-...` |
| `education` | `education.institution` | `UDINUS Semarang` | `None` | `rule_structured` | `33818171-...` |
| `education` | `education.major` | `Teknik Informatika` | `None` | `rule_structured` | `83175139-...` |
| `experience` | `experience.internship.program` | `Bengkel Koding` | `Magang internal kampus` | `historical_reconciliation` | `3ea13c32-...` |
| `experience` | `experience.internship.role` | `Asisten mengajar dosen` | `None` | `historical_reconciliation` | `3ea13c32-...` |
| `experience` | `experience.internship.responsibilities` | `Membantu dosen mengajar dan mengerjakan proyek-proyek yang dapat hibah` | `None` | `historical_reconciliation` | `3ea13c32-...` |
| `profile` | `profile.full_name` | `Muhamad Aris Setiawan` | `None` | `rule_structured` | `65254435-...` |
| `profile` | `profile.name` | `Aris` | `None` | `rule_structured` | `65254435-...` |
| `profile` | `profile.preferred_name` | `Aris` | `None` | `rule_structured` | `65254435-...` |

- `memory_threads`: tetap **3** | `memory_episodes`: tetap **3** | `memory_history`: `5 → 9` | `memory_items_fts`: `5 → 9` | `memory_longitudinal_fts`: tetap **5**.

---

## 11. Bukti Backup & Integritas Database Produksi

- **Backup otomatis pra-rekonsiliasi:** `D:\Experiment Area\Project\CASSANDRA\data\backups\cassandra_pre_reconcile_20261213_183616_908643.db`
- **Verifikasi backup (`verify_database_integrity`):** `True` (`ok`)
- **Verifikasi DB produksi pasca `SAFE_APPLY` #1 & #2:**
  - `PRAGMA integrity_check` = `['ok']`
  - `PRAGMA foreign_key_check` = `[]`

---

## 12. Hasil Verifikasi UI Desktop & Uji Restart Recall Tanpa Chat History

### 12.1 Verifikasi UI Desktop pada Database Produksi Aktual (`data/cassandra.db`)
Dibuka melalui `MemoryManagementDialog(MemoryManager(db_path='data/cassandra.db'))`:
- **Tab 1 — Memori Pribadi:** `9` baris aktif (`Pendidikan`: 3 baris termasuk `Semester 5`; `Pengalaman`: 3 baris `Bengkel Koding`, `Asisten mengajar dosen`, `tanggung jawab proyek hibah`).
- **Tab 2 — Orang → Cinta Dina Puspita:**
  ```text
  DETAIL FAKTA (2)
  - Institusi: UNNES [education.institution] (dari ucapanmu, 13/12/2026 12.59)
  - Program Studi: Kesehatan Masyarakat [education.major] (dari ucapanmu, 13/12/2026 13.07)
  ```
- **Tab 3 — Cerita Penting:** `2` baris aktif utuh.
- **Tab 4 — Topik Berjalan:** `2` baris ongoing utuh.

### 12.2 Uji Live Restart Recall (`Qwen3.5-4B Q4_K_M` CUDA, Zero Chat History, Zero Topic Threads)
Dijalankan pada proses PySide6 baru terhadap **snapshot salinan persis `data/cassandra.db` pasca-rekonsiliasi dengan seluruh `memory_threads` dihapus** (agar terbukti recall 100% berasal dari `Person Facts` & `memory_items` tanpa mengotori `inference_logs` produksi; karena aplikasi host lain saat itu memakai `1.905 MiB` VRAM dari `6.144 MiB`, harness memakai `n_gpu_layers = 26` secara in-memory tanpa mengubah `configs/app_config.json` maupun guard VRAM):
- **Q1 (zero history, 0 threads):** *"Cici kuliah jurusan apa?"*
  - **Respons live `Qwen3.5-4B` (`3.298 ms`, `20,08 tok/s`):**
    > *"Cici kuliah Kesehatan Masyarakat di UNNES. Ada yang ingin ditanyakan lagi tentang hal itu atau obrolan lain?"*
- **Q2 (zero history, 0 threads):** *"Sekarang aku semester berapa dan lagi ikut program magang apa?"*
  - **Respons live `Qwen3.5-4B` (`3.966 ms`, `16,65 tok/s`):**
    > *"Aku tahu kamu sekarang di semester 5 dan sedang magang sebagai asisten mengajar di Bengkel Koding. Ada yang ingin kamu ceritakan tentang kegiatan hari ini atau tentang Cici?"*

---

## 13. Hasil Full Regression Suite

- **`pytest -q tests`:** **1.218 passed, 0 failed** (`719.25s`), mencakup 7 pengujian baru di `tests/test_historical_memory_reconciler.py`, seluruh uji M5.6/M5.6.2, Multi-Fact Batch Persistence, Person Fact Attribution, Speaker Sessions, Social Memory, User Profiles (termasuk static SQL ownership guard), Interaction Rules, dan Rust/PyO3 backend.

---

## 14. Pemisahan Status Verifikasi

| Status | Cakupan |
| :--- | :--- |
| **Implemented** | Audit database produksi M5.7.0, baseline retrieval 10 pertanyaan, `HistoricalMemoryReconciler` dengan 3 mode (`DRY_RUN`, `SAFE_APPLY`, `REVIEW_REQUIRED`), backup online SQLite terverifikasi, isolasi `SAVEPOINT` per kandidat, provenance `InfoSource.RECONCILED_MEMORY` & `reconciled_from`, normalisasi legacy `PersonFact`, perbaikan key-affinity & deduplikasi slot pada `MemoryRetriever`, serta 15+ skenario tes wajib. |
| **Tested** | **Database testing:** 1.218/1.218 passed (`pytest -q tests`) termasuk konflik, ambiguitas nama ganda, pronoun ambigu, unverified provenance, update dengan history, dry-run immutability, dan partial failure SAVEPOINT.<br>**Database salinan produksi:** `DRY_RUN` + `REVIEW_REQUIRED` + `SAFE_APPLY` #1/#2 + retrieval baseline `10/10` + live `Qwen3.5-4B` restart recall tanpa chat history & tanpa Topic Threads.<br>**Database produksi aktual (`data/cassandra.db`):** audit read-only + `SAFE_APPLY` #1 (dengan backup `cassandra_pre_reconcile_20261213_183616_908643.db`) + `SAFE_APPLY` #2 idempotency + verifikasi SQLite (`integrity_check = ok`, `foreign_key_check = []`) + retrieval baseline `10/10` + verifikasi Desktop UI `MemoryManagementDialog`. |
| **Partially Verified** | Uji live generasi `Qwen3.5-4B` dijalankan terhadap snapshot salinan persis `data/cassandra.db` pasca-rekonsiliasi (dengan `memory_threads` dikosongkan dan `n_gpu_layers = 26` in-memory karena 1,9 GiB VRAM host terpakai aplikasi desktop lain) agar tidak mencemari `inference_logs`/`conversation_sessions` produksi; pengguna dapat langsung membuka aplikasi desktop pada `data/cassandra.db` untuk merasakan hasil rekonsiliasi secara langsung. |
| **Not Implemented** | Belum ada tombol UI khusus untuk menjalankan `REVIEW_REQUIRED` interaktif dari jendela Desktop (saat ini tersedia lewat API `HistoricalMemoryReconciler` dan CLI `python -m continual_learning.memory.memory_reconciler`); tidak ada migrasi ke Vector DB / Hybrid RAG M6.0, tidak ada cloud API, tidak ada Profile Picker, dan belum dilakukan `git commit` / `git push` sesuai instruksi. |
