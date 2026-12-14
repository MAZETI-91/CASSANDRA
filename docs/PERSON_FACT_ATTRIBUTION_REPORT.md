# CASSANDRA — Laporan Perbaikan Person Fact Attribution & Structured Attribute Persistence

**Tanggal:** 2026-12-13  
**Branch:** `feature/qwen35-runtime` (belum di-commit / belum di-push)  
**Model Aktif:** `Qwen3.5-4B Q4_K_M` (`qwen35-4b-q4-k-m`, `llama.cpp` CUDA)  
**Skema Database:** SQLite lokal (tanpa skema paralel & tanpa migrasi destruktif — memperkaya `memory_people.relevant_context_json` secara backward-compatible)  
**Status:** Selesai & terverifikasi penuh (**1.211 passed, 0 failed** pada full regression suite + **445 passed, 0 failed** pasca-refinement retrieval + uji live 2-proses OS terpisah PySide6 + `Qwen3.5-4B Q4_K_M` CUDA + dry-run salinan `data/cassandra.db`).

---

## 1. Root Cause Sebenarnya & Lokasi Kegagalan di Pipeline

Audit baca-saja terhadap `data/cassandra.db` dan seluruh alur (`User Message → Entity Resolution → Subject Attribution → Person Attribute Extraction → Memory Validation → Person Fact Persistence → Topic Thread Persistence → UI Refresh`) membuktikan lokasi pasti masalah:

| Tahap Pipeline | Bermasalah? | Bukti & Penyebab Pasti |
| :--- | :---: | :--- |
| **Entity Resolution** | Tidak | `PersonExtractor._mentioned`, `who_is_named`, dan `_from_context` sudah berhasil menyelesaikan `Cici` dan kata ganti `"dia"` ke `person_id = 3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5` (`Cinta Dina Puspita`), termasuk setelah giliran pertanyaan `"kamu tau Cici kuliah dimana?"`. |
| **Person Attribute Extraction** (`core/person_facts.py`) | **Ya (Utama)** | 1) `_PREDICATES` untuk `study_major` hanya mengenali kata `jurusan`, **tidak mengenali `prodi` maupun `program studi`**. Akibatnya, `"kuliah di UNNES"` lolos sebagai `study_place`, sedangkan `"dia ambil prodi Kesehatan Masyarakat"` dan `"dia prodi Kesehatan Masyarakat"` (isi aktual `memory_threads` di `data/cassandra.db`) menghasilkan `[]`.<br>2) `_OWN` / `_OWN_VALUES` tidak mengenali `prodi`, `program studi`, `kampus`, `universitas`, `semester`.<br>3) `_CLAUSE_RE` tidak memisahkan klausa berangkai `dan ambil prodi ...` atau `dan sekarang semester ...`, dan klausa gabungan seperti `"kuliah di UNNES prodi Kesehatan Masyarakat"` sebelumnya tidak dipisah menjadi 2 atribut independen. |
| **Subject Attribution** (`core/attribution.py`, `memory_extractor.py`, `person_extractor.py`) | **Ya (Sekunder)** | 1) `_LEAD_IN` di `core/attribution.py` belum menyertakan `sedangkan` / `sementara`, dan `_PERSON_PREDICATE`/`_ELLIPSIS_RE` belum mencakup `prodi`/`program studi`/`pindah`/`ganti`/`semester`.<br>2) Pada `"Aris kuliah di UDINUS, sedangkan Cici kuliah di UNNES."`, `MemoryExtractor.extract_candidates` hanya mengenali `aku/saya` dan tidak mengekstrak fakta milik pembicara saat menyebut namanya sendiri (`Aris`).<br>3) Di `PersonExtractor._whom`, kalimat multi-orang seperti `"Budi kuliah di ITB, sedangkan Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat."` sebelumnya gagal menyelesaikan `"dia"` karena Cici sudah dikenal (bukan perkenalan baru). |
| **Person Fact Persistence & History** (`fact_records.py`, `longitudinal_memory.py`) | **Ya (Struktur & Riwayat)** | `PersonFact` di `memory_people.relevant_context_json` belum menyimpan `fact_key` kanonis (`education.institution`, `education.major`, dst.), `fact_value`, `confidence`, `status`, maupun `history` riwayat perubahan multi-versi (hanya menyimpan 1 snapshot `replaced` untuk undo). `PersonRecord` juga belum mengekspos `owner_id`. |
| **Topic Thread Persistence** | Dampak | Karena ekstraksi `study_major` gagal, pesan `"kamu tau Cici kuliah dimana? dia prodi Kesehatan Masyarakat"` hanya tercatat di `memory_threads` (`thread_id = da7dbeb2-...`, `"Cerita bersama Cici"`), bukan sebagai `PersonFact` di `memory_people`. |
| **Retrieval & People UI** (`memory_retriever.py`, `memory_dialog.py`) | **Ya (Presentasi & Fokus)** | 1) `_describe_facts` pada Tab `Memori → Orang` hanya mencetak teks mentah (`kuliah di UNNES`) tanpa label terstruktur `Institusi:` / `Program Studi:` dan riwayat perubahan.<br>2) Pada pertanyaan murni pihak ketiga seperti `"Cici kuliah jurusan apa?"`, `MemoryRetriever` sebelumnya tetap menyuntikkan fakta pendidikan milik Aris ke prompt sehingga model berpotensi ikut menyebut jurusan Aris yang tidak ditanyakan. |

---

## 2. Perbaikan yang Diimplementasikan

| File | Perubahan / Fungsi Utama |
| :--- | :--- |
| `core/person_facts.py` | Tambah dukungan `prodi`, `program studi`, `kampus`, `universitas`, `pindah/ganti jurusan/prodi/kampus`, `semester`; pisahkan klausa pendidikan gabungan (`_COMBINED_STUDY_RE` / `_read_predicates`) menjadi 2 `FactStatement` terpisah (`study_place` + `study_major`); tambah pemetaan kanonis `canonical_person_fact()`, `PERSON_FACT_LABELS_ID`, dan `SINGLETON_PERSON_FACT_KEYS`; perbaiki pemisahan `_CLAUSE_RE` untuk `dan/serta` + `sekarang/udah/sudah/masih`. |
| `core/attribution.py` | Tambah `sedangkan|sementara|tetapi|namun|kalau|kalo` ke `_LEAD_IN` serta `prodi|program studi|ngambil|pindah|ganti|semester|...` ke `_PERSON_PREDICATE` dan `_ELLIPSIS_RE`. |
| `continual_learning/memory/person_extractor.py` | Perbaiki `_whom()` agar kata ganti `"dia"` dalam kalimat multi-orang terselesaikan ke subjek tunggal klausa sebelumnya (tanpa menebak saat ambigu). |
| `continual_learning/memory/memory_extractor.py` | Normalisasi penyebutan nama diri pembicara (`"Aris kuliah di UDINUS"`) saat `previous_subject.is_speaker` aktif, tetap memblokir total fakta pihak ketiga (`clause_third_person`) agar tidak bocor ke `memory_items` Aris; perbaiki hitungan `people_count` pada pemulihan perintah simpan eksplisit. |
| `continual_learning/memory/fact_records.py` | Perluas `PersonFact` (backward-compatible pada `memory_people.relevant_context_json`, tanpa tabel paralel) dengan `fact_key`, `fact_value`, `confidence`, `status`, dan `history` imutabel; deduplikasi berdasarkan teks maupun `(fact_key, fact_value)` pada `PersonFacts.tell()`; pertahankan `replaced` untuk rollback `take_back`. |
| `continual_learning/memory/longitudinal_memory.py` | Ekspos `owner_id`, `get_fact(fact_key)`, dan `structured_facts` pada `PersonRecord`; teruskan `fact_key`, `fact_value`, `confidence` dan re-index FTS pada `note_facts()`. |
| `continual_learning/memory/memory_retriever.py` | Format `_facts_about()` dengan label terstruktur + key kanonis (`Institusi (education.institution): UNNES; Program Studi (education.major): Kesehatan Masyarakat`), sisakan budget token khusus untuk `CONFIRMED PERSON`, dan hindari menyuntikkan fakta pendidikan/pekerjaan/profil milik pembicara saat pertanyaan murni menanyakan pihak ketiga tanpa kata ganti orang pertama. |
| `desktop/ui/memory_dialog.py` | Perbarui `_describe_facts()` pada `Memori → Orang` menjadi `DETAIL FAKTA (N)` dengan label terstruktur (`Institusi:`, `Program Studi:`, `Semester:`, dst.), sumber + timestamp, dan `Riwayat sebelumnya:` bila ada pembaruan — tanpa pernah mencampur `memory_threads` ke `DETAIL FAKTA`. |
| `tests/test_person_fact_attribution.py` *(baru)* | 8 skenario pengujian otomatis mencakup seluruh 10 pengujian wajib + People UI + pemisahan Topic Thread. |
| `tests/test_person_facts.py` | Penyesuaian 1 ekspektasi uji klausa gabungan `"Cinta kuliah di UGM jurusan Psikologi."` agar terpisah menjadi `study_place` dan `study_major`. |

---

## 3. Hasil Query Database Sebelum & Sesudah Perbaikan

### A. Salinan `data/cassandra.db` Produksi (Dry-Run Non-Destruktif)

**SEBELUM (`data/cassandra.db`, `person_id = 3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5`, `profile_id = user_aris`):**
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
*(Sementara `Kesehatan Masyarakat` hanya muncul di `memory_threads.last_known_context`: `"kamu tau Cici kuliah dimana? dia prodi Kesehatan Masyarakat"`.)*

**SESUDAH memproses `"Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat."` (pada salinan DB produksi):**
- `person_id`: `3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5` (sama untuk kedua fakta)
- `owner_id` (`profile_id`): `user_aris`
- `relevant_context_json` (total 2 fakta — `UNNES` terdeduplikasi, `Kesehatan Masyarakat` ditambahkan):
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
    "text": "ambil prodi Kesehatan Masyarakat",
    "topic": "study_major",
    "source": "OWNER_STATEMENT",
    "source_request_id": "req-prod-dryrun",
    "told_at": "2026-12-13T07:07:09.667059+00:00",
    "confidence": 0.9,
    "status": "active",
    "fact_key": "education.major",
    "fact_value": "Kesehatan Masyarakat"
  }
]
```
- `memory_items` Aris (`category='education'`): tetap `{'education.institution': 'UDINUS Semarang', 'education.major': 'Teknik Informatika'}` (**0 kebocoran**).

### B. Live Desktop Session A (DB Terisolasi + `Qwen3.5-4B Q4_K_M` CUDA)

- **BEFORE:** `memory_people.relevant_context_json = []`, `memory_threads = []`, Aris `memory_items` = `UDINUS Semarang` & `Teknik Informatika`.
- **Input live:** `"Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat."`
- **AFTER:**
  - `person_id`: `e7c55318-8fc1-478f-9737-a352ee438cba` (`Cinta Dina Puspita`, `preferred_reference = Cici`, `profile_id = user_owner`).
  - Kedua fakta tersimpan aktif dengan `source = "OWNER_STATEMENT"`, `source_request_id = "a817da29-694f-4f4f-b9df-69aeb61e0349"`, `confidence = 0.9`, `status = "active"`, `fact_key = "education.institution"` (`"UNNES"`) dan `fact_key = "education.major"` (`"Kesehatan Masyarakat"`).
  - `memory_threads = []` (**0 thread dibuat** — membuktikan fakta tersimpan langsung sebagai Person Facts, bukan Topic Thread).
  - `memory_items` Aris: tetap `UDINUS Semarang` & `Teknik Informatika`.

---

## 4. Tampilan Detail Fakta Cici di UI (`Memori → Orang → Cinta Dina Puspita`)

Output aktual dari `MemoryManagementDialog._people_inspector` pada uji live Session A:

```text
SIAPA DIA
Nama utama: Cinta Dina Puspita (dari ucapanmu)
Alias: Cinta (dari ucapanmu)
Panggilan darimu: Cici (dari ucapanmu)
Hubungan denganmu: Pasangan / Pacar | Status: Aktif · Terkonfirmasi Pemilik (OWNER_CONFIRMED) | Sumber: owner | Waktu: 13/12/2026 14.07

DETAIL FAKTA (2)
- Institusi: UNNES [education.institution] (dari ucapanmu, 13/12/2026 14.07)
- Program Studi: Kesehatan Masyarakat [education.major] (dari ucapanmu, 13/12/2026 14.07)

CERITA (0)
Belum ada. Nama, panggilan, hubungan, dan fakta tidak dihitung sebagai cerita.

RIWAYAT HUBUNGAN
- [13/12/2026 14.07] Pasangan / Pacar (OWNER_CONFIRMED, sumber: owner)

CATATAN
Pertama disebut: 13/12/2026 14.07 | Terakhir disebut: 13/12/2026 14.07
Pembeda: - | ID: e7c55318-8fc1-478f-9737-a352ee438cba
```

*(Saat program studi diperbarui misalnya ke `Ilmu Gizi`, baris `Riwayat sebelumnya: Kesehatan Masyarakat (...)` otomatis tampil di bawah `Program Studi: Ilmu Gizi`, dan fakta yang hanya ada di `memory_threads` tidak pernah muncul di `DETAIL FAKTA`.)*

---

## 5. Bukti Recall Setelah Full Restart Tanpa Riwayat Percakapan (2 Proses OS Terpisah)

Setelah proses Session A ditutup dan model di-unload sepenuhnya, proses OS baru (Session B) dijalankan terhadap DB yang sama dengan **riwayat chat kosong** dan **`memory_threads = []`**:

- **Query pengguna live:** `"Cici kuliah jurusan apa?"`
- **Retrieval aktual:** `retrieved_threads = ()` (`0` thread), `resolved_people = [e7c55318-8fc1-478f-9737-a352ee438cba]`
- **Context block aktual yang disuntikkan ke `Qwen3.5-4B`:**
  ```text
  CONFIRMED PERSON:
  - Canonical name: Cinta Dina Puspita | User's preferred reference: Cici | Aliases: Cinta Dina Puspita, Cici, Cinta
  - Relationship to user: Pasangan / Pacar | Identity: One person, same person_id (e7c55318-8fc1-478f-9737-a352ee438cba)
  - Names in use: Orang lain biasa memanggilnya "Cinta". Pengguna punya panggilan sendiri untuknya: "Cici". Belum diketahui nama mana yang dia sendiri lebih suka.
  - Person Facts (Cici): Institusi (education.institution): UNNES; Program Studi (education.major): Kesehatan Masyarakat
  ```
- **Respons live `Qwen3.5-4B Q4_K_M` CUDA:**
  > *"Aris, Cici kuliah di UNNES dengan jurusan Kesehatan Masyarakat ya. Ada yang ingin kamu tanyakan lagi tentang dia atau obrolan lainnya?"*

---

## 6. Hasil Regression Test & Status Fitur

- **Full regression suite (`pytest -q tests`):** **1.211 passed, 0 failed** (`611.83s`).
- **Post-refinement targeted regression (9 suite inti: `test_person_fact_attribution.py`, `test_person_attributes.py`, `test_person_facts.py`, `test_person_entity_resolution.py`, `test_automatic_person_registration.py`, `test_social_memory.py`, `test_personal_memory.py`, `test_multifact_batch_memory.py`, `test_personal_fact_resolver.py`):** **445 passed, 0 failed** (`397.09s`).
- **Keutuhan `data/cassandra.db` produksi:** Tidak dimodifikasi selama seluruh uji (`PRAGMA integrity_check = ok`, `schema_ver = 11`, `memory_people = 1`).

### Pemisahan Status Verifikasi
- **Implemented & Tested:** Seluruh 10 skenario wajib (ekstraksi multi-atribut `education.institution` & `education.major` pada pesan tunggal dan multi-turn, subject attribution Aris vs Cici & Budi vs Cici, penyimpanan terstruktur dengan `person_id` + `owner_id` + `OWNER_STATEMENT` + `source_request_id` + `told_at` + `confidence` + `status`, pembaruan dengan riwayat imutabel, deduplikasi repeat & parafrase, pemisahan tegas Person Facts vs Topic Thread, recall live 2-proses setelah restart tanpa chat history dan tanpa Topic Thread, serta tampilan `DETAIL FAKTA` di UI).
- **Belum Diterapkan pada Data Lama Produksi (Sengaja Non-Destruktif):** Record `Cinta Dina Puspita` di `data/cassandra.db` produksi masih hanya memiliki `kuliah di UNNES` (dan `dia prodi Kesehatan Masyarakat` di `memory_threads` lama) karena pengujian tidak menyentuh DB produksi asli. Begitu pengguna menyebut ulang prodi Cici di aplikasi, atau menambahkan lewat tombol `Edit Info / Hubungan`, fakta `education.major = Kesehatan Masyarakat` langsung masuk ke `DETAIL FAKTA` Cici tanpa menduplikasi `UNNES`.
- **Tidak Diubah:** Tidak ada skema paralel, tidak ada migrasi destruktif, arsitektur M5.6/M5.6.2, Multi-Fact Batch Persistence, SQLite, Rust/PyO3, dan `Qwen3.5-4B Q4_K_M` CUDA tetap utuh; belum dilakukan `git commit` / `git push` sesuai instruksi.
