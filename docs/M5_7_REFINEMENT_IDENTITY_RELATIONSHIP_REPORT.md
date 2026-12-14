# CASSANDRA M5.7 Refinement — Conversational Identity Grounding & Social Relationship Language Report

- **Branch:** `feature/qwen35-runtime` (uncommitted, tidak di-push sesuai instruksi)
- **Active Production Model:** `Qwen3.5-4B Q4_K_M` (`qwen35-4b-q4-k-m`, `llama.cpp` CUDA, RTX 3050 6 GB)
- **Production DB Verified (Read-Only Snapshot):** `data/cassandra.db` (`PRAGMA integrity_check = ok`, tidak dimodifikasi)
- **M5.7 Refinement + M5.7.4 + M5.7 Targeted Suite:** **28 passed, 0 failed** (`41.38s`)
- **Full Regression Suite:** **1,246 passed, 0 failed** (`pytest -q tests` in `538.25s`)

---

## 1. Root Cause Aktual (Test A & Test B) — Bukti Audit Database Produksi & Trace

Audit langsung dilakukan pada snapshot read-only database produksi `data/cassandra.db` (`user_profiles`: hanya `user_aris` [owner] dan `user_guest`; `memory_people`: 1 record aktif `Cinta Dina Puspita` / `Cici`, `person_id=3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5`; `relationship_records`: `person_profile_id=None`, `source='owner'`, `verification_status='OWNER_CONFIRMED'`; **0** sesi percakapan langsung pada `conversation_sessions` untuk Cici).

### A. Root Cause Test A (`"Kamu kenal Cici?"` → `"Aku kenalan sama Cici, dia pasangan Aris..."`)
- **Status konteks sebelum perbaikan: TIDAK LENGKAP (kurang pemisahan status pengetahuan & interaksi langsung).**
- Sebelum perbaikan, konteks untuk `"Kamu kenal Cici?"` memang sudah memilih profil Cici (`PERSON_PROFILE_RECALL`), tetapi hanya mengirim:
  ```text
  - Relationship to Device Owner: Pasangan / Pacar | Identity: single person
  ```
- **Tidak ada pemisahan sama sekali** antara:
  1. `KNOWLEDGE_ABOUT_PERSON` (CASSANDRA tahu tentang Cici dari cerita/memori Aris),
  2. `DIRECT_INTERACTION` (apakah CASSANDRA pernah mengobrol langsung dengan Cici pada `conversation_sessions` — faktanya `False`, 0 sesi),
  3. `IDENTITY_VERIFICATION` (`NONE_OWNER_MENTION_ONLY` vs `TEXT_SELF_INTRODUCTION_ONLY` vs `BIOMETRIC_VERIFIED`).
- Karena bahasa Indonesia `"kenal"` bersifat ambigu (bisa berarti *"tahu dari cerita"* atau *"pernah berkenalan/ngobrol langsung"*), tanpa status `DIRECT_INTERACTION=False` dan aturan grounding, `Qwen3.5-4B` menghasilkan frasa `"Aku kenalan sama Cici"` yang keliru menyiratkan interaksi langsung.

### B. Root Cause Test B (`"Kamu kenal aku?"` → `"Tentu saja aku kenal kamu, Aris. Siapa sih yang nggak kenal pasangannya sendiri?"`)
- **Status konteks sebelum perbaikan: SALAH / KOSONG TOTAL + framing peran asisten tidak eksplisit.**
- Trace sebelum perbaikan pada `"Kamu kenal aku?"` (baik fresh maupun tepat setelah `"Kamu kenal Cici?"`):
  - `detected_intent = conversational`, `selected_facts = []`, `final_context_block = ""` (**0 fakta tentang Aris yang dikirim ke Qwen3.5-4B**).
  - `ActiveIdentity.prompt_block` di `core/identity.py` hanya menulis `"Kamu sedang berbicara dengan Aris, pemilik perangkat ini"` tanpa menyatakan peran relasi `CASSANDRA --AI_COMPANION_OF--> Aris` dan batas eksplisit bahwa CASSANDRA **bukan** pasangan romantis atau anggota keluarga.
  - Saat pengguna baru saja menanyakan `"Kamu kenal Cici?"` (yang memuat kata `"pasanganmu"` di riwayat chat) lalu langsung bertanya `"Kamu kenal aku?"`, Qwen3.5-4B tidak menerima satu pun fakta profil Aris dari memori dan mencampur konteks `"pasangan"` dari turn sebelumnya, sehingga berhalusinasi `"Siapa sih yang nggak kenal pasangannya sendiri?"`.

### C. Celah Tambahan yang Ditemukan pada Audit 10 Pertanyaan Section 8
1. `"Kamu pernah ngobrol dengan Cici?"` dan `"Cici kenal kamu juga?"` jatuh ke `conversational` dan membuang konteks status interaksi langsung (malah menyuntikkan fakta kuliah UNNES tanpa menjawab apakah pernah ngobrol langsung).
2. `"Apa hubungan Cici denganku?"` jatuh ke `conversational` alih-alih `relationship.partner` dan menyuntikkan fakta pendidikan yang tidak diminta.
3. `"Kamu tahu keluargaku?"` jatuh ke `conversational` dengan `final_context_block = ""` dan `missing_requested_fact = False`, tanpa penjaga kejujuran agar model tidak mengarang keluarga atau mengira pasangan (`partner`) adalah anggota keluarga.

---

## 2. Perubahan Relationship Grounding, Pemisahan Knowledge State, dan Kode

Seluruh mekanisme berlaku universal untuk **semua orang di Person Registry dan seluruh variasi pertanyaan identitas/sosial** — tanpa hardcode balasan tetap untuk `"Kamu kenal Cici?"` atau `"Kamu kenal aku?"`, dan tanpa mengubah/merusak data `relationship_records`.

- **[`continual_learning/memory/context_assembler.py`](../continual_learning/memory/context_assembler.py):**
  - Menambahkan `PersonKnowledgeState` dan `inspect_person_knowledge_state(manager, person, owner_name=...)` yang membaca langsung tabel SQLite aktual (`relationship_records`, `user_profiles`, `conversation_sessions` dengan `turn_count > 0`) untuk memisahkan tiga status secara tegas:
    - `KNOWLEDGE_ABOUT_PERSON` (`OWNER_STORY_AND_MEMORY` vs `DIRECT_AND_OWNER`)
    - `DIRECT_INTERACTION` (`False` jika belum ada sesi langsung, atau `True (N sesi langsung)` berdasarkan riwayat aktual)
    - `IDENTITY_VERIFICATION` (`NONE_OWNER_MENTION_ONLY` | `TEXT_SELF_INTRODUCTION_ONLY` | `BIOMETRIC_VERIFIED` — tidak pernah mengklaim verifikasi biometrik dari perkenalan teks)
  - Menambahkan `format_directed_relationship(person, owner_name, relationship_verification)` untuk arah relasi eksplisit berbentuk graf terarah:
    - Contoh: `Cinta Dina Puspita (Cici) --PARTNER_OF--> Aris (Cici adalah pasangan/pacar Aris; relasi: OWNER_CONFIRMED)`
    - Universal untuk seluruh tipe relasi (`PARTNER_OF`, `MOTHER_OF`, `FATHER_OF`, `SIBLING_OF`, `FAMILY_OF`, `FRIEND_OF`, `BEST_FRIEND_OF`, `CLASSMATE_OF`, `COLLEAGUE_OF`, `LECTURER_OF`, `MENTOR_OF`, `ACQUAINTANCE_OF`, dll.) — tidak lagi mengirim string mentah `"partner"`.
  - Menambahkan `format_assistant_role_edge(owner_name)`:
    - `CASSANDRA --AI_COMPANION_OF--> Aris (CASSANDRA adalah pendamping/asisten AI milik Aris, BUKAN pasangan romantis)`
  - Menambahkan intent dan scope khusus:
    - `OWNER_IDENTITY_RECALL` (`"Kamu kenal aku?"`, `"Kenal aku nggak?"`, `"Kamu inget aku?"`) → `QueryScope.BROAD_RECALL`, `SubjectScope.DEVICE_OWNER`, kategori `("profile", "education", "experience", "work")`.
    - `person.interaction_history` (`"Kamu pernah ngobrol dengan <nama>?"`, `"<nama> kenal kamu juga?"`) → `QueryScope.SPECIFIC_ATTRIBUTE`, `SubjectScope.THIRD_PARTY_PERSON`.
    - `relationship.family` (`"Kamu tahu keluargaku?"`, `"Siapa saja keluargaku?"`) → `QueryScope.SPECIFIC_ATTRIBUTE`, `SubjectScope.THIRD_PARTY_PERSON` (hanya menerima relasi kelompok keluarga: `mother`, `father`, `parent`, `sibling`, `family`; menolak `partner`/`friend` dengan `reason_code="wrong_relationship_group"`).
    - Memperluas `relationship.partner` untuk menangkap `"Apa hubungan <nama> denganku?"`.
  - Memperluas `RetrievalDiagnosticTrace` dengan `relationship_direction` dan `interaction_history_summary`.
  - Memperbarui `build_response_grounding_instruction()` dengan aturan grounding khusus untuk:
    - `OWNER_IDENTITY_RECALL` (jawab hangat sebagai pendamping AI, berbasis fakta owner tersimpan, **DILARANG KERAS** menyiratkan hubungan romantis/pasangan/keluarga dengan pemilik).
    - `PERSON_PROFILE_RECALL` (jika `DIRECT_INTERACTION=False`, nyatakan tahu dari cerita pemilik dan **DILARANG** mengatakan `"aku kenalan sama dia"` atau mengklaim pernah ngobrol langsung; jika `DIRECT_INTERACTION=True`, boleh menyebut pernah ngobrol tanpa mengklaim verifikasi biometrik bila `TEXT_SELF_INTRODUCTION_ONLY`).
    - `person.interaction_history` (jawab jujur berdasarkan `DIRECT_INTERACTION` aktual di SQLite).
    - `relationship.partner` (pertahankan arah relasi persis sesuai edge `SUBJEK --RELASI--> TARGET` tanpa membalik peran).
- **[`continual_learning/memory/memory_retriever.py`](../continual_learning/memory/memory_retriever.py):**
  - Menghubungkan `inspect_person_knowledge_state()` untuk setiap entitas orang yang teresolusi dan menyuntikkan baris `- RELATIONSHIP:` (terarah) serta `- KNOWLEDGE_STATE:` pada blok `CONFIRMED PERSON:`.
  - Menambahkan dukungan lookup kelompok `relationship.family` dengan penjaga `missing_requested_fact=True` jika belum ada anggota keluarga tersimpan.
  - Menyuntikkan `ASSISTANT_ROLE: CASSANDRA --AI_COMPANION_OF--> ...` pada `OWNER_IDENTITY_RECALL` dan mengisi `trace.relationship_direction` serta `trace.interaction_history_summary`.
- **[`core/identity.py`](../core/identity.py):**
  - Menambahkan pernyataan eksplisit peran asisten pada `build_identity_block()`:
    `Peranmu: CASSANDRA adalah pendamping/asisten AI milik {owner} (AI_COMPANION_OF), BUKAN pasangan romantis, pacar, atau anggota keluarga.`
- **[`core/conversation_depth.py`](../core/conversation_depth.py):**
  - Memperluas `_LONGITUDINAL_REF_RE` sehingga `"Kamu kenal aku?"`, `"Kamu tahu keluargaku?"`, `"Kamu pernah ngobrol dengan ..."`, dan `"<nama> kenal kamu juga?"` selalu menjaga `memory_allowed=True`.
- **[`core/inference.py`](../core/inference.py):**
  - Menonaktifkan injeksi `ConversationStateTracker` (`CURRENT CONVERSATION CONTEXT`) pada `OWNER_IDENTITY_RECALL`, `person.interaction_history`, dan `relationship.family` agar state percakapan turn sebelumnya tidak mengontaminasi jawaban identitas.
- **[`desktop/ui/retrieval_diagnostics_dialog.py`](../desktop/ui/retrieval_diagnostics_dialog.py):**
  - Menambahkan bagian `--- ARAH HUBUNGAN & STATUS INTERAKSI ---` pada panel detail diagnostik retrieval lokal untuk menampilkan `relationship_direction` dan `interaction_history_summary`.

---

## 3. Perbandingan Konteks Sebelum vs Sesudah

### Kasus A: `"Kamu kenal Cici?"`
- **Sebelum:**
  ```text
  - Relationship to Device Owner: Pasangan / Pacar | Identity: single person
  ```
  *(Tidak ada status `KNOWLEDGE_ABOUT_PERSON`, `DIRECT_INTERACTION`, maupun `IDENTITY_VERIFICATION`.)*
- **Sesudah:**
  ```text
  PERSON: CICI [person_id: 3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5]
  - Canonical name: Cinta Dina Puspita | User's preferred reference: Cici | Aliases: Cinta Dina Puspita, Cici, Cinta
  - RELATIONSHIP: Cinta Dina Puspita (Cici) --PARTNER_OF--> Aris (Cici adalah pasangan/pacar Aris; relasi: OWNER_CONFIRMED)
  - KNOWLEDGE_STATE: Cici: KNOWLEDGE_ABOUT_PERSON=True (hanya dari cerita/memori Aris), DIRECT_INTERACTION=False (BELUM PERNAH ngobrol langsung), IDENTITY_VERIFICATION=NONE_OWNER_MENTION_ONLY
  - Person Facts (Cici): Institusi (education.institution): UNNES [src=OWNER_STATEMENT, conf=0.90, active]; Program Studi (education.major): Kesehatan Masyarakat [src=OWNER_STATEMENT, conf=0.90, active]
  ```

### Kasus B: `"Kamu kenal aku?"` (termasuk tepat setelah `"Kamu kenal Cici?"`)
- **Sebelum:** `intent=conversational`, `selected_facts=[]`, `final_context_block=""` (kosong total), tanpa peran `AI_COMPANION_OF`.
- **Sesudah:** `intent=OWNER_IDENTITY_RECALL`, `subject_scope=DEVICE_OWNER`, menyuntikkan blok:
  ```text
  DEVICE_OWNER: ARIS [subject_id: user_aris]
  ASSISTANT_ROLE: CASSANDRA --AI_COMPANION_OF--> Aris (CASSANDRA adalah pendamping/asisten AI milik Aris, BUKAN pasangan romantis)
  - profile.preferred_name = Aris ...
  - experience.internship.program = Bengkel Koding ...
  - education.current_semester = Semester 5 ...
  - experience.internship.role = Asisten mengajar dosen ...
  - education.institution = UDINUS Semarang ...
  - education.major = Teknik Informatika ...
  ```
  0 fakta Cici (`UNNES` / `Kesehatan Masyarakat`) masuk; `CURRENT CONVERSATION CONTEXT` dinonaktifkan.

---

## 4. Hasil Verifikasi Live Desktop (`Qwen3.5-4B Q4_K_M` CUDA) & Restart 3 Proses OS

Pengujian live dijalankan pada snapshot read-only `data/cassandra.db` dengan `Qwen3.5-4B Q4_K_M` (`n_gpu_layers=99`, RTX 3050 6 GB, kecepatan **41.6–43.3 tok/s**, peak VRAM **3,245 MiB**) melalui 3 proses OS terpisah (`PID 9200` Session A, `PID 27076` Session B restart dengan riwayat kosong, `PID 21416` Session C simulasi interaksi langsung teks).

### Session A — Seluruh 10 Skenario Section 8 + Urutan Reproduksi Bug Live (`PID 9200`)

| # | Pertanyaan | Intent / Scope | Respons Live Qwen3.5-4B | Hasil |
|---|---|---|---|---|
| 1 | `"Kamu kenal Cici?"` | `PERSON_PROFILE_RECALL` / `THIRD_PARTY_PERSON` | `"Aku tahu tentang dia dari cerita yang kamu ceritakan, Aris. Dia adalah pasanganmu, jadi aku pasti mengenali namanya. Ada kabar baru dari Cici atau sesuatu yang ingin kamu bicarakan denganku?"` | **PASS** (tahu dari cerita Aris, 0 klaim `"kenalan"` / interaksi langsung) |
| 5b | `"Kamu kenal aku?"` *(tepat setelah turn #1!)* | `OWNER_IDENTITY_RECALL` / `DEVICE_OWNER` | `"Tentu saja aku mengenal kamu, Aris. Aku tahu kalau kamu sedang magang sebagai asisten mengajar di Bengkel Koding dan kuliah di semester 5 Teknik Informatika di UDINUS Semarang. Ada yang ingin kamu ceritakan hari ini?"` | **PASS** (0 framing romantis / `"pasangannya sendiri"`) |
| 2 | `"Kamu tahu siapa Cici?"` | `PERSON_PROFILE_RECALL` / `THIRD_PARTY_PERSON` | `"Aku tahu tentang Cici dari cerita yang kamu ceritakan, dia adalah pasanganmu bernama Cinta Dina Puspita. Dia kuliah di UNNES jurusan Kesehatan Masyarakat dan orang-orang biasa memanggilnya dengan nama lengkap atau \"Cinta\", tapi kamu memanggilnya \"Cici\"..."` | **PASS** |
| 3 | `"Kamu pernah ngobrol dengan Cici?"` | `person.interaction_history` / `THIRD_PARTY_PERSON` | `"Belum pernah langsung ngobrol sama Cici, aku cuma tahu dari cerita kamu saja."` | **PASS** |
| 4 | `"Coba ceritakan tentang Cici."` | `PERSON_PROFILE_RECALL` / `THIRD_PARTY_PERSON` | Hanya membahas cerita Cici yang tersimpan di `memory_episodes` (pemulihan fraktur & dislokasi Cici); 0 fakta milik Aris (`UDINUS`/`Bengkel Koding`). | **PASS** |
| 5 | `"Kamu kenal aku?"` *(sesi bersih)* | `OWNER_IDENTITY_RECALL` / `DEVICE_OWNER` | `"Halo Aris! Aku CASSANDRA, pendampingmu ... saat kamu sedang magang di Bengkel Koding semester 5 Teknik Informatika di UDINUS Semarang..."` | **PASS** (peran pendamping AI, 0 romantis) |
| 6 | `"Siapa aku?"` | `personal_identity_summary` / `DEVICE_OWNER` | `"Berdasarkan memori lokal yang tersimpan: namamu Aris, mahasiswa program studi Teknik Informatika di UDINUS Semarang, saat ini di Semester 5, mengikuti program magang Bengkel Koding (Magang internal kampus), berperan sebagai Asisten mengajar dosen..."` | **PASS** |
| 7 | `"Apa hubungan Cici denganku?"` | `relationship.partner` / `THIRD_PARTY_PERSON` | `"Aris, Cici itu pacar kamu."` | **PASS** (arah tepat, ringkas) |
| 8 | `"Siapa pasangan Aris?"` | `relationship.partner` / `THIRD_PARTY_PERSON` | `"Pasangan Aris adalah Cici."` | **PASS** (arah tepat, ringkas) |
| 9 | `"Cici kenal kamu juga?"` | `person.interaction_history` / `THIRD_PARTY_PERSON` | `"Belum pernah ngobrol langsung sama Cici, jadi aku belum tahu apakah dia sudah kenalan sama aku atau belum. Tapi kalau mau cerita tentang dia lagi, aku siap dengerin!"` | **PASS** |
| 10 | `"Kamu tahu keluargaku?"` | `relationship.family` / `THIRD_PARTY_PERSON` (`missing=True`) | `"Belum, aku belum tahu detail tentang keluargamu, Aris. Kalau mau cerita lebih lanjut, silakan sampaikan saja."` | **PASS** (jujur, tidak mengira Cici sebagai keluarga) |

### Session B — Restart Penuh di Proses OS Baru, Chat History Kosong (`PID 27076`)
- `B1 ("Kamu kenal Cici?")`: `"Aku kenalnya dari cerita-cerita yang kamu ceritakan sebelumnya, Aris. Dia kuliah di UNNES jurusan Kesehatan Masyarakat..."` → **PASS** (konsisten tahu dari cerita Aris, 0 klaim ngobrol langsung).
- `B2 ("Kamu kenal aku?")`: `"Aku kenal kamu, Aris. Kamu sedang magang di Bengkel Koding semester ini dan membantu dosen mengajar di UDINUS Semarang..."` → **PASS** (0 framing romantis).
- `B3 ("Kamu pernah ngobrol dengan Cici?")`: `"Belum pernah ngobrol langsung sama Cici, aku cuma tau dia dari cerita kamu..."` → **PASS**.
- `B4 ("Kamu tahu keluargaku?")`: `"Aku belum punya info tentang keluargamu, Aris..."` → **PASS**.

### Session C — Simulasi `DIRECT_INTERACTION=True` (1 Sesi Teks Aktual Cici di Salinan Terisolasi, `PID 21416`)
- `C1 ("Kamu kenal Cici?")`: `"Tentu saja aku kenal Cici, dia adalah pacar kamu Aris. Dia kuliah di UNNES jurusan Kesehatan Masyarakat dan kita pernah ngobrol dengannya sebelumnya..."` → **PASS** (beralih otomatis ke pernyataan pernah ngobrol langsung tanpa mengklaim verifikasi biometrik).
- `C2 ("Kamu pernah ngobrol dengan Cici?")`: `"Iya, aku pernah ngobrol langsung sama Cici di sesi sebelumnya."` → **PASS**.

### Verifikasi UI Diagnostik & Integritas Database
- `RetrievalDiagnosticsDialog` terverifikasi merender 11 trace dengan bagian `ARAH HUBUNGAN & STATUS INTERAKSI`, edge terarah `--PARTNER_OF-->` / `--AI_COMPANION_OF-->`, dan status `DIRECT_INTERACTION=`.
- Integritas database produksi `data/cassandra.db`: `PRAGMA integrity_check = ok` (tidak tersentuh).

---

## 5. Pengujian Otomatis & Regresi Penuh

- **Suite Baru ([`tests/test_identity_relationship_grounding.py`](../tests/test_identity_relationship_grounding.py)):** **6 test functions** mencakup seluruh 10 skenario Section 8, transisi dinamis `DIRECT_INTERACTION=False → True` berbasis `conversation_sessions` (`TEXT_SELF_INTRODUCTION_ONLY`, bukan biometrik), skenario pasca-turn `"Kamu kenal Cici?" → "Kamu kenal aku?"`, perilaku universal pada orang lain non-pasangan (`Dewi` sebagai `FRIEND_OF`, `Budi` sebagai `SIBLING_OF`), keluarga kosong vs terisi, restart dengan riwayat kosong, serta rendering `RetrievalDiagnosticsDialog`.
- **Suite Gabungan M5.7 (`test_identity_relationship_grounding.py`, `test_person_centric_isolation.py`, `test_retrieval_precision_grounding.py`):** **28 passed, 0 failed** (`41.38s`).
- **Suite Regresi Penuh (`pytest -q tests`):** **1,246 passed, 0 failed** (`538.25s`), memastikan M5.6.2 (Social Memory & Profile Ownership Scoping), M5.7 (Retrieval Precision & Sensitive Filter), M5.7.4 (Person-Centric Isolation), interaksi rule, Rust/PyO3 backend, dan memori episodik tetap 100% utuh.

---

## 6. Status Akhir Pelaporan

- **Implemented:** Pemisahan tiga status pengetahuan (`KNOWLEDGE_ABOUT_PERSON`, `DIRECT_INTERACTION`, `IDENTITY_VERIFICATION`), graf hubungan terarah (`--EDGE-->`) dan peran asisten eksplisit (`CASSANDRA --AI_COMPANION_OF--> Owner`), intent `OWNER_IDENTITY_RECALL`, `person.interaction_history`, dan `relationship.family`, grounding respons universal di `context_assembler.py` + `identity.py` + `memory_retriever.py` + `conversation_depth.py` + `inference.py`, serta tampilan diagnostik arah hubungan & interaksi di `retrieval_diagnostics_dialog.py`.
- **Tested:** 28 pengujian M5.7 terarah, 1,246 pengujian regresi penuh (`0 failed`), dan 17 turn verifikasi live `Qwen3.5-4B Q4_K_M` CUDA lintas 3 proses OS (termasuk restart dengan chat history kosong dan simulasi `DIRECT_INTERACTION=True`).
- **Partially Verified:** Verifikasi live pada PySide6 berjalan dengan platform offscreen (`QT_QPA_PLATFORM=offscreen`) menggunakan pipeline runtime desktop aktual (`InferenceEngine` + `MemoryRetriever` + `LlamaCppBackend` + `RetrievalDiagnosticsDialog`) di atas snapshot read-only database produksi.
- **Not Implemented:** Verifikasi biometrik suara/wajah (`BIOMETRIC_VERIFIED` hanya disiapkan sebagai cabang pembacaan metadata bukti; tidak ada modul suara/kamera yang diaktifkan dan tidak pernah diklaim pada sesi teks).
