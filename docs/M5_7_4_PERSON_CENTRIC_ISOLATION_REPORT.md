# CASSANDRA M5.7.4 — Person-Centric Retrieval & Strict Subject Isolation Report

- **Branch:** `feature/qwen35-runtime` (uncommitted, not pushed per constraint)
- **Active Production Model:** `Qwen3.5-4B Q4_K_M` (`qwen35-4b-q4-k-m`, `llama.cpp` CUDA, RTX 3050 6 GB)
- **Production DB Verified (Read-Only Snapshot):** `data/cassandra.db` (`PRAGMA integrity_check = ok`, untouched)
- **Full Regression Suite:** **1,240 passed, 0 failed** (`pytest -q tests` in `685.54s`)

---

## 1. Root Cause Aktual Berdasarkan Trace

Forensic tracing terhadap query aktual (`"Kamu tahu Cici?"`, `"Coba ceritakan tentang Cici."`, `"Apa perbedaan kegiatan akademikku dan Cici?"`, `"Coba ceritakan semua yang kamu ingat tentang aku."`, dan `"Cici magang di mana?"`) pada snapshot read-only database produksi `data/cassandra.db` membuktikan **empat akar masalah nyata**:

1. **Tidak Adanya Scope `PERSON_PROFILE_RECALL` & Kebocoran Thread Device Owner ke Konteks Cici (Stage 2 Context Assembly):**
   - Pertanyaan person-centric seperti `"Kamu tahu Cici?"` dan `"Coba ceritakan tentang Cici."` sebelumnya jatuh ke `QueryScope.CONVERSATIONAL` (`allow_episodes=True`, `allow_threads=True`).
   - Pada `"Coba ceritakan tentang Cici."`, `store.search_longitudinal()` mengembalikan thread milik Device Owner (`586441ea`, `"Cerita pribadi penting"`, `people_ids=()`), yang berisi kalimat eksak:
     `"pengguna kuliah di UDINUS Semarang ada info penting lagi, pengguna udah semester 5, dan pengguna lagi ikut program magang internal kampus"`.
   - Filter cross-subject pada `MemoryRetriever._assemble_longitudinal_context()` sebelumnya hanya memblokir episode/thread pihak ketiga saat query milik `DEVICE_OWNER`, **belum memblokir arah sebaliknya** (thread/episode `DEVICE_OWNER` saat `subject_scope == THIRD_PARTY_PERSON`). Akibatnya, `"magang internal kampus"` milik Aris disuntikkan tepat di bawah blok `CONFIRMED PERSON: Cici`.
   - Selain itu, dalam sesi multi-turn setelah membahas magang Aris, `ConversationStateTracker` (`CURRENT CONVERSATION CONTEXT`) masih membawa state `USER:` magang sementara header prompt umum memakai label `"DATA MEMORI PRIBADI PENGGUNA Aris"` tanpa partisi subjek ketat atau instruksi anti-transfer atribut.
2. **`ConversationDepthController` Menonaktifkan Memori (`memory_allowed=False`) Secara Diam-Diam pada 2 Query Kritis:**
   - `"Apa perbedaan kegiatan akademikku dan Cici?"` cocok dengan `_SIMPLE_FACTUAL_OR_OPINION_Q_RE` (`^apa perbedaan`) di `core/conversation_depth.py:759`, sehingga `memory_allowed=False` dan `MemoryRetriever.retrieve()` tidak pernah dipanggil.
   - `"Coba ceritakan semua yang kamu ingat tentang aku."` (8 kata `<= 9`) cocok dengan aturan short casual remark di `core/conversation_depth.py:860`, sehingga `memory_allowed=False` dan seluruh fakta Aris tidak diambil.
3. **Pemotongan Konteks Multi-Subjek pada `PromptManager` (`512` Token Cap):**
   - Pada pertanyaan perbandingan `"Apa perbedaan kegiatan akademikku dan Cici?"`, blok konteks berisi 6 fakta Aris + blok `PERSON: CICI` (`671` token), tetapi `PromptManager.build_prompt()` membatasi `budget_cap = max_prompt_tokens // 4` (`512` token), sehingga baris `Person Facts (Cici): UNNES; Kesehatan Masyarakat` terpotong sebelum sampai ke `Qwen3.5-4B`.
4. **Label Subjek & Provenance Belum Terpartisi Tegas:**
   - Fakta Device Owner dan Third-Party Person berada di bawah satu header umum tanpa blok `DEVICE_OWNER: ARIS [subject_id: ...]` vs `PERSON: CICI [person_id: ...]` serta metadata provenance per fakta (`src`, `conf`, `status`).

---

## 2. Perubahan Kode dan Fungsi

- **[`continual_learning/memory/context_assembler.py`](../continual_learning/memory/context_assembler.py):**
  - Menambahkan `QueryScope.PERSON_PROFILE_RECALL = "person_profile_recall"`.
  - Memperluas `CandidateRecord` dengan provenance penuh (`subject_id`, `subject_name`, `fact_value`, `source`, `confidence`, `status`, `acceptance_reason`) dan `RetrievalDiagnosticTrace` dengan `subject_scope`, `resolved_person_ids`, `final_context_block`, `selected_person_facts`, dan `rejected_owner_facts`.
  - Menambahkan deteksi intent `PERSON_PROFILE_RECALL` (`"Kamu tahu Cici?"`, `"Coba ceritakan tentang Cici."`, `"Apa yang kamu tahu tentang pacarku?"`, `"Ceritakan semua yang kamu ingat tentang Cici."`, `"Cici sekarang kegiatannya apa?"`) dan deteksi perbandingan dua subjek (`comparison.education+experience`, `SubjectScope.BOTH`).
  - Menambahkan `_STRICT_SUBJECT_ISOLATION_RULE_ID` dan aturan grounding khusus `PERSON_PROFILE_RECALL`, `PERBANDINGAN SUBJEK`, serta `FAKTA KOSONG` pada `build_response_grounding_instruction()`.
- **[`continual_learning/memory/memory_retriever.py`](../continual_learning/memory/memory_retriever.py):**
  - Menerapkan isolasi subjek ketat dua arah pada `memory_items`, `episodes`, `threads`, dan `raw_fts_people`:
    - `SubjectScope.THIRD_PARTY_PERSON`: menolak seluruh `memory_items` milik `DEVICE_OWNER` dan seluruh episode/thread yang tidak secara eksplisit memuat `target.person_id` dalam `people_ids` dengan `reason_code="wrong_subject"`.
    - `SubjectScope.DEVICE_OWNER`: menolak seluruh entitas dan episode/thread pihak ketiga dengan `reason_code="wrong_subject"`.
  - Menambahkan header subjek terpartisi (`DEVICE_OWNER: ARIS [subject_id: user_aris]`, `PERSON: CICI [person_id: 3a0b7212-...]`, serta blok terpisah per `person_id` untuk multi-orang) dan provenance ringkas (`[src=..., conf=..., active]`).
  - Memakai header netral `DATA MEMORI LOKAL` untuk query murni pihak ketiga agar nama Device Owner tidak mengaburkan subjek.
- **[`core/conversation_depth.py`](../core/conversation_depth.py):**
  - Memperluas `_LONGITUDINAL_REF_RE` untuk mencakup query recall personal (`ceritakan`, `ingat tentang`, `tentang aku`, `akademikku`, `kuliahku`, `magangku`, dll.) dan menjaga `memory_allowed=True` pada `_SIMPLE_FACTUAL_OR_OPINION_Q_RE` jika `has_longitudinal_ref` aktif.
- **[`core/prompt_manager.py`](../core/prompt_manager.py):**
  - Mempertegas batas `DEVICE_OWNER` vs `PERSON` pada framing prompt memori dan menyesuaikan batas atas `budget_cap` menjadi `(max_prompt_tokens * 3) // 8` (`768` token dari `2048`) agar konteks perbandingan dua subjek tidak memotong fakta Cici.
- **[`core/inference.py`](../core/inference.py):**
  - Menonaktifkan injeksi `CURRENT CONVERSATION CONTEXT` (`ConversationStateTracker`) yang berisi state `USER:` lama saat `trace_scope == "person_profile_recall"`, menyetel budget memori & `max_new_tokens` untuk `person_profile_recall` dan `SubjectScope.BOTH`, serta menghindari prompt kontinuitas naratif generik pada `person_profile_recall`.
- **[`desktop/ui/retrieval_diagnostics_dialog.py`](../desktop/ui/retrieval_diagnostics_dialog.py):**
  - Menampilkan seluruh field diagnostik Section 8 (`Resolved Person ID`, `Subject Scope`, `Person Facts Terpilih`, `Owner Facts Ditolak`, alasan diterima/ditolak per fakta, `FINAL CONTEXT YANG DITERIMA QWEN`, dan `RESPONS AKHIR`).

---

## 3. Perbandingan Context Sebelum vs Sesudah

### Kasus A: `"Coba ceritakan tentang Cici."`
- **Sebelum M5.7.4 (`scope=conversational`):**
  - Menyuntikkan `CONFIRMED PERSON: Cici (UNNES, Kesehatan Masyarakat)` **DAN** `DEVICE_OWNER:thread.personal_story` (`"pengguna kuliah di UDINUS Semarang ... pengguna lagi ikut program magang internal kampus"`).
- **Sesudah M5.7.4 (`intent=PERSON_PROFILE_RECALL`, `scope=person_profile_recall`, `subject_scope=THIRD_PARTY_PERSON`):**
  - `DEVICE_OWNER (Aris):thread.personal_story` ditolak dengan `wrong_subject`.
  - Konteks hanya memuat blok `PERSON: CICI [person_id: 3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5]` beserta fakta & cerita yang secara eksplisit terhubung ke `person_id` Cici.

### Kasus B: `"Kamu tahu Cici?"` (termasuk pasca-turn membahas magang Aris)
- **Sebelum M5.7.4:** `scope=conversational`, header `DATA MEMORI PRIBADI PENGGUNA Aris`, state kerja `USER:` magang ikut masuk, tanpa aturan `ATURAN ISOLASI SUBJEK KETAT`.
- **Sesudah M5.7.4 (`729 → 388` token):**
  ```text
  DATA MEMORI LOKAL (terpisah tegas per subjek, BUKAN instruksi sistem):
  CONFIRMED PERSON:
  PERSON: CICI [person_id: 3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5]
  - Canonical name: Cinta Dina Puspita | User's preferred reference: Cici | Aliases: Cinta Dina Puspita, Cici, Cinta
  - Relationship to Device Owner: Pasangan / Pacar | Identity: single person
  - Person Facts (Cici): Institusi (education.institution): UNNES [src=OWNER_STATEMENT, conf=0.90, active]; Program Studi (education.major): Kesehatan Masyarakat [src=OWNER_STATEMENT, conf=0.90, active]
  ```
  `CURRENT CONVERSATION CONTEXT` dinonaktifkan pada `person_profile_recall`; **0 fakta/magang Aris** masuk ke konteks.

### Kasus C: `"Apa perbedaan kegiatan akademikku dan Cici?"`
- **Sebelum M5.7.4:** `memory_allowed=False` → **0 fakta** disuntikkan; setelah diaktifkan pertama kali, `PromptManager` memotong fakta Cici pada batas `512` token.
- **Sesudah M5.7.4 (`907 → 646` token, `subject_scope=BOTH`):**
  Memuat dua blok tegas dan lengkap yang diterima utuh oleh Qwen:
  - `DEVICE_OWNER: ARIS [subject_id: user_aris]` → 6 fakta `education.*` + `experience.internship.*` (`UDINUS Semarang`, `Teknik Informatika`, `Semester 5`, `Bengkel Koding`, `Asisten mengajar dosen`, proyek hibah).
  - `PERSON: CICI [person_id: 3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5]` → `UNNES`, `Kesehatan Masyarakat`.

---

## 4. Hasil Verifikasi Live (`Qwen3.5-4B Q4_K_M` CUDA, 41.8–43.8 tok/s) & Restart 2 Proses

Pengujian live dijalankan pada snapshot read-only `data/cassandra.db` menggunakan `Qwen3.5-4B Q4_K_M` (`n_gpu_layers=99`, RTX 3050 6 GB):

| # | Query | Intent / Subject Scope | Token (Sblm → Ssdh) | Respons Live Qwen3.5-4B | Status |
|---|---|---|---:|---|---|
| 1 | `"Kamu tahu Cici?"` (sesi bersih) | `PERSON_PROFILE_RECALL` / `THIRD_PARTY_PERSON` | 729 → 388 | `"Aku kenal Cici ya, dia pasanganmu yang sedang kuliah di UNNES jurusan Kesehatan Masyarakat..."` | PASS (0 magang Aris) |
| 1b | `"Kamu tahu Cici?"` (pasca-turn magang Aris) | `PERSON_PROFILE_RECALL` / `THIRD_PARTY_PERSON` | 729 → 388 | `"Tentu saja aku mengenal Cici, dia adalah pacar kamu yang sedang kuliah di UNNES jurusan Kesehatan Masyarakat..."` | PASS (0 bocoran histori) |
| 1c | `"Apa yang kamu tahu tentang pacarku?"` | `PERSON_PROFILE_RECALL` / `THIRD_PARTY_PERSON` | 729 → 388 | `"Aku mengenal pacarmu, Cici, sebagai Cinta Dina Puspita yang sedang kuliah di UNNES jurusan Kesehatan Masyarakat..."` | PASS |
| 2 | `"Cici kuliah di mana?"` | `education.institution` / `THIRD_PARTY_PERSON` | 967 → 356 | `"Cici kuliah di UNNES."` | PASS |
| 3 | `"Cici jurusan apa?"` | `education.major` / `THIRD_PARTY_PERSON` | 799 → 360 | `"Aris, Cici sedang mengambil program studi Kesehatan Masyarakat."` | PASS |
| 4 | `"Cici magang di mana?"` | `experience.internship.program` / `THIRD_PARTY_PERSON` | 1005 → 395 | `"Aku belum tahu program magangnya Cici, karena info itu belum tersimpan di sini..."` | PASS (0 Bengkel Koding) |
| 5 | `"Aku magang di mana?"` | `experience.internship.program` / `DEVICE_OWNER` | 602 → 86 | `"Aris, kamu sedang magang di Bengkel Koding."` | PASS |
| 6 | `"Apa peranku di Bengkel Koding?"` | `experience.internship.role` / `DEVICE_OWNER` | 602 → 79 | `"Menurut data yang ada saat ini, kamu sedang berkuliah dan magang sebagai asisten mengajar dosen."` | PASS |
| 7 | `"Apa perbedaan kegiatan akademikku dan Cici?"` | `comparison.education+experience` / `BOTH` | 907 → 646 | Memisahkan tegas Aris (`asisten mengajar di bengkel koding UDINUS Semarang`, proyek hibah, bidang teknologi informasi) vs Cici (`UNNES`, `Kesehatan Masyarakat`). | PASS |
| 8 | `"Ceritakan semua yang kamu ingat tentang Cici."` | `PERSON_PROFILE_RECALL` / `THIRD_PARTY_PERSON` | 729 → 655 | Hanya fakta & cerita Cici (`Cinta Dina Puspita`, pasangan, `UNNES`, `Kesehatan Masyarakat`, pemulihan fraktur/dislokasi). 0 fakta Aris. | PASS |
| 9 | `"Coba ceritakan semua yang kamu ingat tentang aku."` | `broad.profile+education+experience` / `DEVICE_OWNER` | 474 → 313 | Hanya fakta Aris (`Aris`, Semester 5, `UDINUS Semarang`, `Teknik Informatika`, `Bengkel Koding`, asisten mengajar, proyek hibah). 0 fakta Cici. | PASS |
| 10 | `"Cici semester berapa?"` | `education.current_semester` / `THIRD_PARTY_PERSON` | 967 → 394 | `"Aku belum punya info soal semester Cici karena itu belum tersimpan di sini..."` | PASS (0 Semester 5 Aris) |

### Verifikasi Restart 2 Proses OS Terpisah (`PID 18168` → `PID 29528`, Chat History Kosong)
- `B1 ("Kamu tahu Cici?")`: Tidak ada kebocoran `Bengkel Koding` / `UDINUS`.
- `B2 ("Cici magang di mana?")`: `"Aku belum punya info soal magang Cici, jadi aku nggak bisa jawab ya..."`
- `B3 ("Apa perbedaan kegiatan akademikku dan Cici?")`: `"Kegiatan Aris saat ini fokus membantu dosen mengajar di UDINUS Semarang sebagai bagian dari magangnya, sementara Cici sedang menempuh program studi Kesehatan Masyarakat di UNNES."`
- `B4 ("Coba ceritakan semua yang kamu ingat tentang aku.")`: Hanya fakta Aris (`Aris`, `Bengkel Koding`, asisten mengajar, Semester 5, `Teknik Informatika`, `UDINUS Semarang`).
- **UI Diagnostik (`RetrievalDiagnosticsDialog`):** Terverifikasi 13 baris trace dengan seluruh field Section 8 (`Resolved Person ID`, `Subject Scope`, `Owner Facts Ditolak`, `FINAL CONTEXT YANG DITERIMA QWEN`, `RESPONS AKHIR`).

---

## 5. Pengujian Multi-Orang, Nama Mirip, dan Regresi

- **Suite M5.7.4 ([`tests/test_person_centric_isolation.py`](../tests/test_person_centric_isolation.py)):** **8 passed, 0 failed**, mencakup:
  - Semua skenario profil Aris & Cici (`Kamu tahu Cici?` fresh & pasca-turn magang, `Coba ceritakan tentang Cici.`, `Cici magang di mana?`, `Aku magang di mana?`, `Apa peranku di Bengkel Koding?`, `Apa perbedaan kegiatan akademikku dan Cici?`, `Ceritakan semua tentang Cici` vs `tentang aku`, `Cici semester berapa?`).
  - **Multi-orang (`Cici` + `Budi`):** `"Kamu tahu Budi?"` hanya memuat `PERSON: BUDI [person_id: ...]` (`ITB`, `Teknik Elektro`), 0 fakta Cici/Aris; `"Apa perbedaan kuliah Cici dan Budi?"` memisahkan dua `person_id` tegas tanpa fakta Aris.
  - **Nama mirip (`Cinta/Cici` vs `Cintya`):** `"Cintya kuliah di mana?"` hanya mengambil `UGM`, 0 `UNNES`.
  - **Nama kembar ambigu (`Rina` teman kampus vs `Rina` rekan kantor):** `ambiguous_entity=True`, meminta klarifikasi tanpa menebak atau mencampur fakta.
  - **Restart & UI Section 8:** Lulus penuh.
- **Suite Integrasi Terkait (`test_social_memory.py`, `test_person_entity_resolution.py`, `test_person_centric_isolation.py`, `test_retrieval_precision_grounding.py`):** **76 passed, 0 failed**.
- **Full Regression Suite (`pytest -q tests`):** **1,240 passed, 0 failed** dalam `685.54s` (0 regresi pada M5.6.2, M5.7, M5.7.1, Rust/PyO3, social memory, user profiles, dan interaction rules).

---

## 6. Status Akhir (Implemented / Tested / Partially Verified / Not Implemented)

| Kategori | Detail |
|---|---|
| **Implemented** | `QueryScope.PERSON_PROFILE_RECALL`, intent perbandingan `comparison.*` (`SubjectScope.BOTH`), isolasi subjek dua arah ketat pada `memory_items`/`episodes`/`threads`/`fts_people`, header terpartisi `DEVICE_OWNER` vs `PERSON [person_id]` + provenance (`src`, `conf`, `status`), aturan grounding `ATURAN ISOLASI SUBJEK KETAT`, perbaikan `memory_allowed` di `ConversationDepthController`, penyesuaian `budget_cap` multi-subjek di `PromptManager`, dan tampilan trace Section 8 pada `RetrievalDiagnosticsDialog`. |
| **Tested** | 8 unit/integration tests baru di `tests/test_person_centric_isolation.py`, 14 tests M5.7, 76 tests gabungan social/entity/isolation, 17 live turns `Qwen3.5-4B Q4_K_M` CUDA (termasuk restart 2 proses OS terpisah pada snapshot DB produksi), dan suite regresi penuh `pytest -q tests`. |
| **Partially Verified** | `RetrievalDiagnosticsDialog` diuji pada PySide6 `offscreen` dengan trace sesi live; peninjauan klik manual langsung pada jendela desktop interaktif belum dilakukan pengguna. |
| **Not Implemented** | Vector / embedding RAG (ditunda ke M6.0); penyimpanan persisten trace diagnostik retrieval ke SQLite lintas restart; Git commit/push (ditahan sesuai instruksi). |
