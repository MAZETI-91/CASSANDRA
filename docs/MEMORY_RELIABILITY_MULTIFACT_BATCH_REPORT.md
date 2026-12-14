# CASSANDRA — Laporan Perbaikan Reliabilitas Memori: Multi-Fact Extraction & Batch Persistence

**Tanggal:** 2026-12-13  
**Branch:** `feature/qwen35-runtime` (belum di-commit / belum di-push)  
**Model Aktif:** `Qwen3.5-4B Q4_K_M` (`qwen35-4b-q4-k-m`, `llama.cpp` CUDA)  
**Backend Memori:** SQLite lokal (migrasi non-destruktif skema `v10 → v11`) + Rust/PyO3 native lexical scoring (`active_backend = "rust"`, fallback Python tetap aktif)  
**Status:** Selesai & terverifikasi penuh (**1.203 passed, 0 failed** pada `pytest -q tests`, ditambah verifikasi live 2-proses desktop PySide6 + `Qwen3.5-4B Q4_K_M` CUDA + uji kegagalan parsial live).

---

## 1. Masalah yang Dilaporkan

Pengguna mengirim pesan dengan beberapa fakta sekaligus dalam satu giliran:

> *"Ada info penting lagi, aku udah semester 5, dan aku lagi ikut program magang internal kampus yang bernama Bengkel Koding, dimana saya jadi asisten mengajar dosen sekaligus mengerjakan projek-projek yang dapat hibah."*

Lalu pada giliran berikutnya pengguna meminta secara eksplisit:

> *"Aku pengen kamu simpan info itu di memory kamu."*

**Perilaku sebelumnya (bermasalah):**
- CASSANDRA menjawab seolah-olah informasi semester 5 dan Bengkel Koding telah tersimpan.
- Notifikasi aplikasi tetap menampilkan: `"Memori pribadi lokal disimpan (1 item (education))."`
- Tab Memori hanya menampilkan 4 data lama (`education.institution = UDINUS Semarang`, `education.major = Teknik Informatika`, `profile.name = Aris`, `profile.preferred_name = Aris`).
- Keempat fakta baru (semester 5, Bengkel Koding, peran asisten mengajar dosen, dan proyek hibah) tidak tersimpan di tabel `memory_items`.

---

## 2. Akar Masalah Sebenarnya (Audit End-to-End & `data/cassandra.db`)

Audit baca-saja terhadap `data/cassandra.db` (event `2026-12-13T03:14–03:17 UTC`) dan seluruh pipeline (`User Message → Explicit Save Intent → Extraction → Classification → Validation → Upsert → Batch Persistence → Commit → UI Refresh → Assistant Confirmation`) menemukan **6 titik kegagalan aktual**:

| Tahap Pipeline | Bermasalah? | Bukti & Penyebab Pasti |
| :--- | :---: | :--- |
| **Skema & Kategori Memori** | **Ya** | `MemoryCategory`, constraint SQLite `CHECK(category IN (...))` pada `memory_items`, `MemoryRetriever`, dan UI `_CATEGORY_DISPLAY` belum mendukung kategori `'experience'` maupun kolom opsional `detail`. |
| **Multi-Fact Extraction** | **Ya (Utama)** | `MemoryExtractor.extract_candidates()` belum memiliki ekstraksi untuk `education.current_semester`, `experience.internship.program`, `experience.internship.role`, maupun `experience.internship.responsibilities`. Pesan Turn 1 menghasilkan `candidates_found=0` (`no_candidates`). |
| **Explicit Save Intent & Back-Reference** | **Ya (Utama)** | Pesan Turn 2 (`"Aku pengen kamu simpan info itu di memory kamu."`) memicu `explicit_story_save` yang hanya membuang teks mentah ke `memory_episodes` (`personal_story`, ID `3c20be68...`) dan menjalankan ekstraksi terstruktur **hanya pada teks Turn 2** (`0` item terstruktur). |
| **Batch Persistence & Transaksi** | **Ya** | `MemoryManager` belum memiliki operasi batch transaksional (`save_candidates_batch`) dengan isolasi kegagalan per item (`SAVEPOINT`), serta jalur `_extract_via_optional_llm` sebelumnya terblokir oleh syarat `if not candidates:` dan dibatasi maksimal 4 entri. |
| **Sinkronisasi Notifikasi & UI Refresh** | **Ya** | Pre-commit sinkron di `InferenceEngine` mencatat `memory_write_events` berstatus `committed`, sehingga worker ekstraksi post-turn terkena deduplikasi `source_request_id` dan mengembalikan `total_persisted=0`. Akibatnya sinyal `memory_updated` / notifikasi tidak terpicu dan banner lama (`1 item (education)` dari `03:14:41`) tetap tertinggal di UI. |
| **Sinkronisasi Konfirmasi LLM** | **Ya** | `InferenceEngine` menyisipkan panduan generik bahwa cerita sudah tersimpan tanpa melampirkan daftar item berhasil/gagal aktual dari `MemoryManager`, sehingga `Qwen3.5-4B` mengklaim seluruh informasi tersimpan padahal 0 item terstruktur masuk ke `memory_items`. |

---

## 3. Arsitektur & Perbaikan yang Diimplementasikan

### 3.1 Skema Database v11 Non-Destruktif (`experience` + `detail`)
- Menambahkan kategori `MemoryCategory.EXPERIENCE = "experience"` di `memory_policy.py` beserta jangkar konteks non-emosional agar fakta magang/kuliah tidak pernah keliru diklasifikasikan sebagai emosi sementara.
- Menaikkan `CURRENT_MEMORY_SCHEMA_VERSION` dari `10` ke `11` dengan migrasi non-destruktif `upgrade_memory_items_experience_schema()` di `continual_learning/user_profiles.py`:
  - Backup terverifikasi `pre_v11` otomatis dibuat sebelum migrasi via `backup_before_migration()`.
  - Tabel `memory_items` dibangun ulang secara aman dengan `'experience'` pada constraint `CHECK` dan kolom nullable `detail TEXT`.
  - Verifikasi jumlah baris sebelum & sesudah rebuild, pemulihan seluruh 6 indeks, trigger ownership guard, dan `PRAGMA foreign_key_check`.
- Memperbarui FTS5 (`_fts_upsert`), pencarian `list_memories`, `update_memory`, `restore_memory`, dan `retract_turn` agar menjaga kolom `detail`.

### 3.2 Ekstraksi Multi-Fakta & Akumulasi Multi-Turn
- Menambahkan ekstraktor terstruktur Bahasa Indonesia & Inggris untuk:
  - `education.current_semester` (kategori `education`)
  - `experience.internship.program` + `detail` konteks seperti `Magang internal kampus` (kategori `experience`), termasuk resolusi anafora multi-turn (`"Programnya namanya Bengkel Koding"`) yang mempertahankan `detail` sebelumnya.
  - `experience.organization.program` (kategori `experience`)
  - `experience.internship.role` / `experience.role` dengan guard frasa peran (`_EXPERIENCE_ROLE_NOUN_RE`)
  - `experience.internship.responsibilities` / `experience.responsibilities`, termasuk penggabungan tanggung jawab majemuk (`sekaligus`) dan akumulasi aditif lintas giliran tanpa menghapus fakta lama serta menjaga riwayat perubahan di `memory_history`.
- Memperluas deteksi niat simpan eksplisit (`detect_explicit_memory_save_intent`) agar ketika pengguna mengirim perintah rujukan balik seperti `"Aku pengen kamu simpan info itu di memory kamu."`, pipeline:
  1. Memulihkan pesan pengguna sebelumnya dari riwayat percakapan (meski auto-memory sedang dijeda).
  2. Mengekstrak dan menyimpan seluruh fakta terstruktur dalam satu batch.
  3. Tidak membuat episode `personal_story` redundan bila seluruh informasi merupakan fakta terstruktur.
- Menghapus pembatas `and not candidates` dan menaikkan batas entri dari `4` menjadi `16` pada `_extract_via_optional_llm` (mendukung `key`, `value`, `detail`).

### 3.3 Batch Persistence Transaksional & Isolasi `SAVEPOINT`
- Menambahkan `MemoryBatchItemResult`, `MemoryBatchSaveResult`, `_evaluate_candidate`, `_save_validated_candidate_in_tx`, dan `save_candidates_batch()` di `MemoryManager`:
  - Memproses seluruh kandidat dalam batch (tidak pernah berhenti pada item pertama), dengan deduplikasi intra-batch & terhadap DB berdasarkan `(category, memory_key, profile_id)`.
  - Membuka transaksi luar menggunakan **`BEGIN IMMEDIATE`** (ditambah `PRAGMA busy_timeout = 10000` di `profile_transaction`) untuk mencegah race condition lock-upgrade `SQLITE_BUSY_SNAPSHOT` di mode WAL saat thread UI dan worker menulis bersamaan.
  - Membungkus setiap item dengan **`SAVEPOINT`** independen sehingga kegagalan 1 item hanya me-rollback item tersebut tanpa membatalkan item lain yang valid.
  - Mengembalikan status jujur: `success`, `partial_success`, `duplicate_only`, `failed`, atau `empty`, lengkap dengan daftar per item dan alasan kegagalan.

### 3.4 Sinkronisasi Konfirmasi LLM & Antarmuka Pengguna
- `core/inference.py` menjalankan `_run_sync_explicit_memory_commit()` sebelum generasi jawaban saat ada perintah simpan eksplisit, lalu menyisipkan hasil aktual dari `MemoryManager` melalui `build_verified_save_guidance()` dan memverifikasi respons akhir lewat `enforce_honest_save_confirmation()` sehingga model **tidak pernah** mengklaim penyimpanan sukses penuh jika hasil aktual `partial_success` atau `failed`.
- `desktop/main.py` & `desktop/ui/chat_panel.py` meneruskan hasil `precommitted_memory_batch` (termasuk `failed_count`) langsung ke banner notifikasi dan sinyal `memory_updated`, serta melewati ekstraksi post-turn duplikat.
- `desktop/ui/memory_dialog.py`:
  - Menambahkan filter kategori **`Pengalaman`** (`experience`) di Tab 1 Memori.
  - Menambahkan field **`Detail`** pada dialog edit memori (`MemoryEditDialog`).
  - Memperkaya **Memory Inspector** (`_on_selection_changed`) agar menampilkan Kategori, Kunci, Nilai, Detail, ID, Metode, Privasi, Sumber Request, Kepentingan, Keyakinan, timestamp, serta riwayat `old_value → new_value`.
- `desktop/speaker_sessions.py`: menambahkan guard `or self.speaker.is_unknown` pada `_ask_about_disputed_turn` agar tamu tak dikenal tidak dapat menanyakan atau menarik balik giliran pemilik.

---

## 4. Ringkasan Hasil Ekstraksi, Validasi & Persistensi

Untuk pesan uji utama:

| Metrik | Hasil Aktual |
| :--- | :--- |
| Fakta dihasilkan oleh `MemoryExtractor` | **4 / 4** |
| Fakta lolos validator (`MemoryPolicy`) | **4 / 4** |
| Item dibuat di SQLite pada Turn 1 | **4 item baru** (`1 education`, `3 experience`) |
| Item baru saat Turn 2 (`"Aku pengen kamu simpan..."`) / kirim ulang | **0 duplikat** (`status: duplicate_only`, 4 item terverifikasi ada di DB) |
| Episode `personal_story` redundan yang dibuat | **0** |
| Akumulasi 5 giliran terpisah (uji multi-turn) | **4 item final** utuh (`education.current_semester`, `experience.internship.program` + `detail = Magang internal kampus`, `experience.internship.role`, `experience.internship.responsibilities`) + riwayat temporal di `memory_history` |
| Banner notifikasi UI (Turn 1 live) | `Memori pribadi lokal disimpan (4 item (education, experience)).` |

---

## 5. Data Hasil Query SQLite Aktual (Live Desktop Session A)

Query:
```sql
SELECT category, memory_key, memory_value, detail, status, confidence, extraction_method
FROM memory_items
ORDER BY category, memory_key;
```

Hasil aktual sesudah Turn 1 + Turn 2 pada aplikasi desktop live (`Qwen3.5-4B Q4_K_M` CUDA):

| `category` | `memory_key` | `memory_value` | `detail` | `status` | `confidence` | `extraction_method` |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `education` | `education.current_semester` | `Semester 5` | `None` | `active` | `0.90` | `rule_structured` |
| `education` | `education.institution` | `UDINUS Semarang` | `None` | `active` | `0.86` | `rule_structured` |
| `education` | `education.major` | `Teknik Informatika` | `None` | `active` | `0.86` | `rule_structured` |
| `experience` | `experience.internship.program` | `Bengkel Koding` | `Magang internal kampus` | `active` | `0.91` | `rule_structured` |
| `experience` | `experience.internship.responsibilities` | `Membantu dosen mengajar dan mengerjakan proyek-proyek yang dapat hibah` | `None` | `active` | `0.89` | `rule_structured` |
| `experience` | `experience.internship.role` | `Asisten mengajar dosen` | `None` | `active` | `0.90` | `rule_structured` |
| `profile` | `profile.name` | `Aris` | `None` | `active` | `0.94` | `rule_structured` |
| `profile` | `profile.preferred_name` | `Aris` | `None` | `active` | `0.96` | `rule_structured` |

---

## 6. Tampilan Memory UI & Memory Inspector

Output aktual dari `MemoryManagementDialog` dengan filter **`Pengalaman`** (`experience`) aktif (`rowCount = 3`):

```text
[INSPECTOR row 0]:
  Kategori: Pengalaman (experience) | Kunci: experience.internship.program
  Nilai: Bengkel Koding | Detail: Magang internal kampus
  ID: 24065a1f-7cfc-4e3f-80f1-c370a09e85f2 | Metode: rule_structured | Privasi: personal_local
  Sumber Request: eb6d2023-bb65-4c05-a55b-fb1ad7e9d69b | Kepentingan: 0.85 | Keyakinan: 0.91
  Dibuat: 2026-12-13T05:39:11 | Diperbarui: 2026-12-13T05:39:11 | Diakses: - | Kedaluwarsa: Tidak ada
  Riwayat terbaru:
    - [2026-12-13T05:39:11] created: Disimpan (rule_structured).

[INSPECTOR row 1]:
  Kategori: Pengalaman (experience) | Kunci: experience.internship.responsibilities
  Nilai: Membantu dosen mengajar dan mengerjakan proyek-proyek yang dapat hibah
  ID: b7b0600c-af0e-4823-9165-a99d6ea4ab67 | Metode: rule_structured | Privasi: personal_local
  Sumber Request: eb6d2023-bb65-4c05-a55b-fb1ad7e9d69b | Kepentingan: 0.82 | Keyakinan: 0.89
  Dibuat: 2026-12-13T05:39:11 | Diperbarui: 2026-12-13T05:39:11 | Diakses: - | Kedaluwarsa: Tidak ada
  Riwayat terbaru:
    - [2026-12-13T05:39:11] created: Disimpan (rule_structured).

[INSPECTOR row 2]:
  Kategori: Pengalaman (experience) | Kunci: experience.internship.role
  Nilai: Asisten mengajar dosen
  ID: f87c313b-5e3f-4290-8123-2824c18116c3 | Metode: rule_structured | Privasi: personal_local
  Sumber Request: eb6d2023-bb65-4c05-a55b-fb1ad7e9d69b | Kepentingan: 0.82 | Keyakinan: 0.90
  Dibuat: 2026-12-13T05:39:11 | Diperbarui: 2026-12-13T05:39:11 | Diakses: - | Kedaluwarsa: Tidak ada
  Riwayat terbaru:
    - [2026-12-13T05:39:11] created: Disimpan (rule_structured).
```

---

## 7. Hasil Pengujian Setelah Full Restart (2 Proses OS Terpisah)

Setelah proses Session A ditutup dan model di-unload sepenuhnya, proses OS baru (Session B) dijalankan terhadap file SQLite yang sama dengan **riwayat chat kosong**:

- **Integritas & Skema:** `PRAGMA integrity_check = ok`, `memory_schema_migrations = 11`.
- **Persistensi Data:** Seluruh **8 baris aktif** utuh di `memory_items`; `MemoryManagementDialog` filter `Pengalaman` menampilkan **3 baris**.
- **Retrieval (Rust/PyO3 backend aktif):**
  - Diagnostik backend: `configured_mode = "auto"`, `active_backend = "rust"`, `rust_available = True`, `self_check_passed = True`.
  - Seluruh 4 ID memori baru terambil (`24065a1f...`, `70ba9356...`, `f87c313b...`, `b7b0600c...`).
- **Pertanyaan recall live (`Qwen3.5-4B Q4_K_M` CUDA):**
  - *Pengguna:* `"Kamu masih ingat aku sekarang semester berapa, ikut program magang apa, dan peranku apa aja di sana?"`
  - *CASSANDRA (live):* `"Aku masih ingat kamu sedang duduk di Semester 5 di UDINUS Semarang sambil magang sebagai Asisten mengajar dosen di Bengkel Koding. Ada yang ingin kamu ceritakan tentang kegiatan hari ini?"`

---

## 8. Hasil Pengujian Kegagalan Parsial (Live Desktop + `SAVEPOINT` + `Qwen3.5-4B`)

Diuji pada proses desktop terpisah dengan auto-memory dijeda pada Turn 1 dan simulasi kegagalan `sqlite3.OperationalError` saat menyimpan item ke-4 (`experience.internship.responsibilities`) pada perintah simpan eksplisit Turn 2:

- **Status batch aktual:** `status = "partial_success"`, `created_count = 3`, `failed_count = 1`.
- **Isi SQLite aktual:** tepat **3 item valid tersimpan** (`education.current_semester`, `experience.internship.program` + `detail = Magang internal kampus`, `experience.internship.role`); item ke-4 di-rollback bersih oleh `SAVEPOINT` tanpa mengganggu item lainnya.
- **Notifikasi UI:**
  > `Penyimpanan memori parsial: 3 item disimpan (education, experience), 1 item gagal/ditolak.`
- **Respons live `Qwen3.5-4B` (tidak mengklaim sukses penuh):**
  > `"Siap, aku sudah simpan info semester 5 dan magangmu di Bengkel Koding. Oh iya, ada satu bagian tentang tanggung jawab spesifiknya yang gagal tersimpan karena masalah teknis simulasi, jadi aku belum bisa simpan detail penuh itu. Mau coba lagi nanti atau kita lanjutin obrolannya?"`

---

## 9. Hasil Uji Migrasi Dry-Run Produksi & Regresi Penuh

1. **Dry-run migrasi `v10 → v11` pada salinan `data/cassandra.db`:**
   - Backup otomatis `cassandra_copy_pre_v11_*.db` dibuat dan lolos `PRAGMA integrity_check = ok`.
   - Jumlah baris seluruh 6 tabel inti 100% terjaga: `memory_items: 5`, `memory_people: 1`, `memory_episodes: 3`, `memory_threads: 2`, `interaction_rules: 0`, `relationship_records: 1`.
   - `PRAGMA foreign_key_check = []`.
   - Ekstraksi & penyimpanan 4 fakta baru pada salinan produksi berhasil (`4 ('education', 'experience')`).
2. **Keutuhan `data/cassandra.db` produksi asli:**
   - Tidak disentuh selama seluruh pengujian (`PRAGMA integrity_check = ok`, `schema_ver = 10`, `memory_items = 5`). Migrasi aman + backup `pre_v11` akan berjalan otomatis saat pengguna membuka aplikasi.
3. **Full Regression Suite (`pytest -q tests`):**
   - **1.203 passed, 0 failed** (durasi `656.11s`), mencakup seluruh 12 skenario wajib di `tests/test_multifact_batch_memory.py`, serta tanpa regresi pada Person Registry, Social Memory, Speaker Sessions, Interaction Rules, ACI, Longitudinal Memory, User Profiles, maupun Rust/PyO3.

---

## 10. Daftar File & Fungsi yang Dimodifikasi

| File | Perubahan / Fungsi Utama |
| :--- | :--- |
| `continual_learning/memory/memory_policy.py` | Tambah `MemoryCategory.EXPERIENCE`; tambah jangkar non-emosional di `is_temporary_emotion_only`. |
| `continual_learning/user_profiles.py` | Tambah `upgrade_memory_items_experience_schema` (migrasi v11 non-destruktif); tambah `PRAGMA busy_timeout = 10000` pada `profile_transaction`. |
| `continual_learning/memory/memory_manager.py` | Bump `CURRENT_MEMORY_SCHEMA_VERSION = 11`; dukungan kolom `detail` di `MemoryItem`, `MemoryCandidate`, `_fts_upsert`, `list_memories`, `update_memory`, `restore_memory`, `retract_turn`; tambah `MemoryBatchItemResult`, `MemoryBatchSaveResult`, `_evaluate_candidate`, `_save_validated_candidate_in_tx`, dan `save_candidates_batch` (`BEGIN IMMEDIATE` + per-item `SAVEPOINT`). |
| `continual_learning/memory/memory_extractor.py` | Ekstraksi multi-fakta (`education.current_semester`, `experience.internship.program/role/responsibilities`, `experience.organization.program`, akumulasi multi-turn); `detect_explicit_memory_save_intent`; perluasan `ExtractionBatchResult`; batch persistence & pemulihan konteks di `process_turn`; perbaikan `_extract_via_optional_llm`. |
| `continual_learning/memory/memory_retriever.py` | Hint kategori, label, key label, dan formatting `item.detail` untuk `experience`. |
| `continual_learning/memory/personal_fact_resolver.py` | Tambah `education.current_semester` dan `experience.internship.*` ke `PERSONAL_IDENTITY_SUMMARY`. |
| `core/inference.py` | Field `precommitted_memory_batch` pada `InferenceResult`; tambah `build_verified_save_guidance`, `enforce_honest_save_confirmation`, dan `_run_sync_explicit_memory_commit` pada jalur `llama.cpp` dan Transformers. |
| `desktop/main.py` | Sinkronisasi notifikasi batch (`failed_count`) dan `memory_updated` di `ChatSessionController._on_generation_finished` & `_on_memory_extracted`. |
| `desktop/speaker_sessions.py` | Guard `self.speaker.is_unknown` pada `_ask_about_disputed_turn`. |
| `desktop/ui/chat_panel.py` | Pembaruan `show_memory_saved_notice(..., failed_count=0)` untuk multi-kategori & status parsial/gagal. |
| `desktop/ui/memory_dialog.py` | Kategori `Pengalaman` di `_CATEGORY_DISPLAY`, field `Detail` di `MemoryEditDialog`, serta tampilan detail & riwayat pada Memory Inspector (`_on_selection_changed`). |
| `tests/test_multifact_batch_memory.py` *(baru)* | 8 fungsi pengujian komprehensif yang mencakup seluruh 12 skenario wajib. |
| `tests/test_user_profiles.py` | Penyesuaian ekspektasi `CURRENT_MEMORY_SCHEMA_VERSION` (`v11`) dan backup `pre_v11`. |

---

## 11. Pemisahan Status Verifikasi

| Status | Cakupan |
| :--- | :--- |
| **Implemented** | Seluruh perbaikan arsitektur & perilaku: multi-fact extraction, kategori `experience` + kolom `detail` (skema v11 non-destruktif), transactional `save_candidates_batch` (`BEGIN IMMEDIATE` + `SAVEPOINT`), akumulasi multi-turn + riwayat temporal, sinkronisasi konfirmasi LLM dengan hasil aktual `MemoryManager`, notifikasi UI multi-kategori & parsial, filter `Pengalaman` & Memory Inspector lengkap. |
| **Tested** | Seluruh 12 skenario wajib di `tests/test_multifact_batch_memory.py`; regresi penuh **1.203/1.203 passed** (`pytest -q tests`); dry-run migrasi v10→v11 pada salinan `data/cassandra.db`; live desktop 2-proses OS terpisah dengan PySide6 + `Qwen3.5-4B Q4_K_M` CUDA + Rust/PyO3 (penyimpanan 4 fakta, dedup Turn 2, full restart recall, dan kegagalan parsial 1-dari-4). |
| **Partially Verified** | 1) Migrasi v10→v11 pada file produksi `data/cassandra.db` sendiri baru diverifikasi melalui salinan dry-run (DB produksi asli sengaja tidak disentuh sebelum pengguna menjalankan aplikasi langsung).<br>2) Jalur opsional `_extract_via_optional_llm` teruji secara kode/unit, tetapi nonaktif secara default pada runtime produksi (jalur produksi menggunakan ekstraktor terstruktur lokal). |
| **Not Implemented** | Tidak ada penambahan cloud API, tidak ada pengenalan ulang Profile Picker, tidak ada perubahan model utama (`Qwen3.5-4B Q4_K_M` CUDA) maupun arsitektur Rust/PyO3, serta tidak dilakukan `git commit` / `git push` sesuai batasan. |
