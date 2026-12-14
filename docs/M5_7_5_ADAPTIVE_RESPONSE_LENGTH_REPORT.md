# CASSANDRA M5.7.5 — Adaptive Response Length & Conversation Depth Integration Report

- **Branch:** `feature/qwen35-runtime` (uncommitted, tidak di-push sesuai constraint)
- **Active Production Model (Dibaca Dinamis dari `configs/app_config.json`):** `qwen35-4b-q4-k-m` (`Qwen3.5-4B Q4_K_M`, `llama.cpp` CUDA, RTX 3050 6 GB)
- **Production DB Verified (Read-Only Snapshot):** `data/cassandra.db` (`PRAGMA integrity_check = ok`, tidak dimodifikasi)
- **Targeted M5.7.5 + M5.7 Suite:** **37 passed, 0 failed** (`24.96s`)
- **Full Regression Suite:** **1,255 passed, 0 failed** (`pytest -q tests` in `647.34s`)

---

## 1. Root Cause Respons Terlalu Panjang / Tidak Proporsional

Audit terhadap `core/conversation_depth.py`, `core/conversation_policy.py`, `core/inference.py`, `core/social_profile.py`, `continual_learning/memory/context_assembler.py`, dan `continual_learning/memory/memory_retriever.py` menemukan **lima akar masalah nyata**:

1. **Tidak Adanya Dimensi `ResponseScope` Terpisah dari `ConversationLevel`:**
   - Pertanyaan sosial ringan seperti `"Kamu tahu Cici?"` sebelumnya tidak cocok dengan aturan greeting/simple-fact (dan `has_longitudinal_ref=True` melewati aturan 10), sehingga jatuh ke fallback Rule 16 (`CONVERSATIONAL`, `SHORT`, `SINGLE_OPEN`, `max_questions=1`, `140` token).
   - Akibatnya, `InferenceEngine` melihat `trace_scope == "person_profile_recall"` dan menaikkan `effective_max_new = max(effective_max_new, 240)` sekaligus **melewati** `build_response_relevance_guidance()`, sehingga model membalas beberapa kalimat lengkap dengan penutup generik (*"Ada kabar baru dari Cici atau sesuatu yang ingin kamu bicarakan denganku?"*).
2. **Interaksi Silang Depth × Scope Belum Ada:**
   - Pertanyaan satu fakta (`"Aku semester berapa?"`) saat `DEEP_TALK` aktif tidak mempertahankan `conversation_level=DEEP_TALK` sambil mengunci `response_scope=DIRECT_FACT` agar tetap 1 kalimat.
   - Permintaan analisis (`"Bantu analisis bagaimana mengatur kuliah dan magang."`) tidak cocok dengan `_DEEP_TALK_EXPLICIT_RE` maupun `_DIRECT_SOLUTION_RE`, sehingga jatuh ke fallback `SHORT (140 token)` alih-alih naik ke cakupan `ANALYSIS` komprehensif.
3. **Explicit User Override Belum Lengkap dan Terkalahkan pada `DEEP_TALK`:**
   - Kondisi `if (explicit_brief or style.length == BRIEF) and level != ConversationLevel.DEEP_TALK` sebelumnya mengabaikan permintaan eksplisit *"jawab singkat aja"* saat pengguna sedang di level `DEEP_TALK`.
   - Override gaya penjelas (*"Coba jelaskan seperti dosen"*) dan broad recall (*"Rangkum semuanya"*) belum dikenali sebagai `explicit_user_override` khusus.
   - `PersonalFactResolver` sebelumnya langsung memotong jalur LLM bahkan ketika pengguna secara eksplisit meminta *"Jelaskan lebih detail"*.
4. **Celah Kategori & Penutupan Respons `DEEP`:**
   - Kata `"pendidikan"` belum terdaftar pada `_CATEGORY_HINTS["education"]` di `memory_retriever.py` dan `asks_magang_and_semester` di `context_assembler.py`, sehingga `"Coba rangkum pendidikan dan magangku."` belum otomatis membawa seluruh kategori `education + experience`.
   - Saat jawaban `DEEP` mencapai batas `deep_max_new_tokens=448` (`finish_reason == "length"`), baris terakhir bisa terpotong di tengah kalimat tanpa pemangkasan bersih ke tanda baca akhir kalimat utuh.
5. **Diagnostik Panjang & Kedalaman Respons Belum Tercatat:**
   - `RetrievalDiagnosticTrace` dan `RetrievalDiagnosticsDialog` belum menyimpan maupun menampilkan 8 field diagnostik M5.7.5 (`detected_conversation_depth`, `detected_response_scope`, `selected_response_length`, `explicit_user_override`, `response_budget`, `actual_response_length`, `question_budget`, `final_response`), dan turn non-memori belum memunculkan trace diagnostik lokal.

---

## 2. Komponen ACI M5.1 Lama yang Digunakan Kembali (Tanpa Duplikasi)

Seluruh fondasi M5.1 dipertahankan dan diperluas secara aditif:
- **`ConversationLevel` (4 level utuh):** `CASUAL`, `CONVERSATIONAL`, `REFLECTIVE`, `DEEP_TALK`.
- **`ConversationDepthController`, `ResponseLength`, `InteractionStyle`, `QuestionStrategy`, `UserNeed`:** digunakan langsung sebagai satu-satunya mesin strategi percakapan per turn.
- **`ConversationStateTracker`:** tidak diduplikasi; tetap dipakai sebagai working conversation state tunggal di `InferenceEngine`.
- **Listen-Before-Advising & Question Budget (`enforce_question_budget` di `core/conversation_policy.py`):** dipertahankan dan dihubungkan dengan `ResponseScope` (`DIRECT_FACT` / `concise` / `SIMPLE_SOCIAL` person-check → `question_budget=0`).
- **Social Style Reader (`core/social_profile.py` → `resolve_turn_style`, `read_style_statements`):** digunakan kembali untuk membedakan override satu turn (`Scope.MESSAGE`, non-permanen) dari preferensi permanen (`Scope.LASTING`).
- **Adaptive Greeting & Session Continuity:** tetap utuh tanpa perubahan destruktif.

---

## 3. Perubahan Implementasi

- **[`core/conversation_depth.py`](../core/conversation_depth.py):**
  - Menambahkan enum `ResponseScope` (8 nilai: `DIRECT_FACT`, `SIMPLE_SOCIAL`, `MULTI_FACT`, `BROAD_RECALL`, `EXPLANATION`, `ANALYSIS`, `REFLECTIVE`, `ACTION_PLANNING`) dan dataclass `ResponseBudget`.
  - Memperluas `ConversationStrategy` dengan `response_scope`, `explicit_user_override`, dan `response_budget`.
  - Menambahkan `_detect_history_depth()`, `detect_explicit_user_override()` (`concise`, `detailed`, `explanatory_persona:<persona>`, `listen_only`, `broad_recall`), dan `compute_response_budget()`.
  - Memisahkan perilaku `ConversationLevel` × `ResponseScope` (`DEEP_TALK + DIRECT_FACT → concise`, `CASUAL + ANALYSIS → DEEP`, `REFLECTIVE + REFLECTIVE → 1–3 paragraf pendek / 40–120 kata listen-before-advising`, `CASUAL + SIMPLE_SOCIAL → 1 kalimat <=25 kata`), dengan prioritas tertinggi pada explicit user override saat ini (sementara preferensi tersimpan tidak merusak explicit deep talk).
  - Menjaga konsistensi follow-up (`history_depth`) dan reset instan pada topic shift (`topic_shifted=True`).
- **[`core/conversation_policy.py`](../core/conversation_policy.py):**
  - Memperluas `build_response_relevance_guidance()` agar mendukung `response_scope` dan `explicit_user_override` untuk seluruh 8 cakupan respons tanpa memaksakan penutup generik.
- **[`continual_learning/memory/context_assembler.py`](../continual_learning/memory/context_assembler.py):**
  - Menambahkan 7 field diagnostik baru (`detected_conversation_depth`, `detected_response_scope`, `selected_response_length`, `explicit_user_override`, `response_budget`, `actual_response_length`, `question_budget`) melengkapi `final_response` pada `RetrievalDiagnosticTrace` + `to_dict()`.
  - Memperbarui `build_response_grounding_instruction()` agar `PERSON_PROFILE_RECALL + SIMPLE_SOCIAL` (`"Kamu tahu Cici?"`) menjaga jawaban 1 kalimat hangat (<=25 kata, nama + hubungan dari cerita pemilik, tetap menjaga `DIRECT_INTERACTION=False` dan `ATURAN ISOLASI SUBJEK KETAT`), sementara `BROAD_RECALL` tetap merangkum profil lengkap.
  - Memperluas deteksi `pendidikan` pada `asks_magang_and_semester` dan menetapkan `subject_scope=DEVICE_OWNER` saat tidak ada pihak ketiga disebut.
- **[`continual_learning/memory/memory_retriever.py`](../continual_learning/memory/memory_retriever.py):**
  - Menambahkan `"pendidikan"` pada `_CATEGORY_HINTS["education"]`.
  - Memperluas `attach_final_response()` untuk mengisi seluruh 8 field diagnostik M5.7.5 (termasuk `actual_response_length` dalam jumlah kata) dan membuat trace lokal ringan pada turn tanpa retrieval memori sehingga setiap turn dapat diaudit.
- **[`core/inference.py`](../core/inference.py):**
  - Menghubungkan `response_scope` & `explicit_user_override` ke `build_response_grounding_instruction()`, `build_response_relevance_guidance()`, `effective_max_new`, `effective_q_budget`, `InferenceResult`, dan `attach_final_response()` (jalur `llama.cpp`, `PersonalFactResolver`, maupun `transformers`).
  - Memastikan explicit override (`detailed`, `explanatory_persona`, `ANALYSIS`/`EXPLANATION`) melewati shortcut 1-baris `PersonalFactResolver` agar dilayani lengkap oleh LLM dengan memori lokal terverifikasi.
  - Menambahkan `_trim_incomplete_tail_if_truncated()` sehingga apabila generasi menyentuh batas token (`finish_reason == "length"`), fragmen akhir yang belum selesai dipangkas bersih ke batas kalimat utuh terakhir.
- **[`desktop/ui/retrieval_diagnostics_dialog.py`](../desktop/ui/retrieval_diagnostics_dialog.py):**
  - Menambahkan bagian `--- ADAPTIVE RESPONSE LENGTH & DEPTH (M5.7.5) ---` menampilkan seluruh 8 field diagnostik secara lokal.

---

## 4. Hasil Pengujian Empat Level, Override, & Matriks Silang (Live Configured Qwen)

Pengujian live dijalankan membaca model aktif secara dinamis dari `configs/app_config.json` (`qwen35-4b-q4-k-m`, `llama.cpp` CUDA) pada snapshot read-only `data/cassandra.db` lintas 2 proses OS terpisah (`PID 9028` Session A, `PID 35148` Session B restart dengan riwayat chat kosong).

### A. Empat Level & Proporsionalitas Panjang Nyata (5 kata → 269 kata)

| # | Skenario / Query | Depth × Scope | Length / Override | Jumlah Kata & Tanya | Respons Live Qwen | Status |
|---|---|---|---|---:|---|---|
| 1 | `"Kamu tahu Cici?"` | `CASUAL` × `SIMPLE_SOCIAL` | `very_short` / `-` | **14 kata**, `0?` | `"Tentu saja, aku tau tentang dia dari ceritamu—Cici itu Cinta Dina Puspita, pasanganmu."` | **PASS** (1 kalimat, 0 profil dump, 0 bocoran Aris) |
| 2 | `"Aku kuliah di mana?"` | `CASUAL` × `DIRECT_FACT` | `direct` / `-` | **5 kata**, `0?` | `"Kamu kuliah di UDINUS Semarang."` | **PASS** (hanya institusi) |
| 3 | `"Aku semester berapa?"` | `CASUAL` × `DIRECT_FACT` | `direct` / `-` | **5 kata**, `0?` | `"Kamu sedang menempuh Semester 5."` | **PASS** (hanya semester) |
| 4 | `"Coba rangkum pendidikan dan magangku."` | `CONVERSATIONAL` × `MULTI_FACT` | `medium` / `-` | **55 kata**, `0?` | Merangkum Semester 5, Teknik Informatika, UDINUS Semarang, magang internal Bengkel Koding, asisten mengajar dosen, proyek hibah. 0 Cici/medis. | **PASS** |
| 5 | `"Aku sedang merasa kewalahan."` | `REFLECTIVE` × `REFLECTIVE` | `medium` / `-` | **114 kata**, `0?` *(Restart B3: **85 kata**, `1?`)* | Empatik, 2 paragraf pendek, mengakui perasaan, **listen-before-advising** tanpa solusi terburu-buru. | **PASS** |
| 6 | `"Bantu analisis bagaimana mengatur kuliah dan magang."` | `DEEP_TALK` × `ANALYSIS` | `deep` / `-` | **269 kata**, `1?` | Analisis 3 bagian terstruktur (time-blocking, sinergi asisten mengajar + TI, batas energi & komunikasi dosen), berbasis fakta Semester 5 UDINUS + Bengkel Koding, berakhir tuntas. | **PASS** |

### B. Explicit User Override (Prioritas Tertinggi & Non-Permanen)

| # | Query Override | Depth × Scope | Override / Length | Jumlah Kata & Tanya | Hasil Live | Status |
|---|---|---|---|---:|---|---|
| 7 | `"Bantu analisis bagaimana mengatur kuliah dan magang, jawab singkat aja."` | `DEEP_TALK` × `ANALYSIS` | `concise` / `very_short` | **21 kata**, `0?` | Turun dari 269 kata → **21 kata** (1 kalimat inti); tidak mengubah preferensi permanen. | **PASS** |
| 8a | `"Jelaskan lebih detail tentang peran dan tanggung jawabku di Bengkel Koding."` | `CONVERSATIONAL` × `EXPLANATION` | `detailed` / `deep` | **252 kata**, `1?` | Penjabaran 4 paragraf detail peran asisten mengajar & proyek hibah, tuntas. | **PASS** |
| 8b | `"Coba jelaskan seperti dosen kenapa keseimbangan belajar dan istirahat itu penting."` | `CONVERSATIONAL` × `EXPLANATION` | `explanatory_persona:dosen` / `deep` | **244 kata**, `0?` | Penjelasan akademis ala dosen (konsolidasi memori, kortisol, time-blocking), tuntas. | **PASS** |
| 8c | `"Minggu ini tugas rasanya numpuk banget, aku cuma mau didengarkan dulu."` | `REFLECTIVE` × `REFLECTIVE` | `listen_only` / `short` | **26 kata**, `1?` | Murni mendengarkan dan memberi ruang cerita, **0 solusi/saran**. | **PASS** |

### C. Pertanyaan Singkat dalam Deep Talk, Analisis dalam Casual, Follow-Up, & Topic Shift

| # | Skenario Kontekstual | Depth × Scope | Length | Jumlah Kata & Tanya | Hasil Live | Status |
|---|---|---|---|---:|---|---|
| 9 | `"Aku semester berapa?"` *(di tengah sesi aktif `DEEP_TALK`)* | `DEEP_TALK` × `DIRECT_FACT` | `direct` | **6 kata**, `0?` | `"Kamu sedang di semester 5 kuliah."` — tetap singkat meski `DEEP_TALK` aktif! | **PASS** |
| 10 | `"Bantu analisis bagaimana mengatur kuliah dan magang."` *(di tengah sesi `CASUAL`)* | `CASUAL` × `ANALYSIS` | `deep` | **241 kata**, `0?` | Naik menjadi analisis komprehensif 4 paragraf tuntas meski sesi sebelumnya ringan! | **PASS** |
| 11 | Follow-up pasca `"Aku sedang merasa kewalahan."` | `REFLECTIVE` × `REFLECTIVE` | `medium` | **92 kata**, `0?` | Menjaga level `REFLECTIVE` dan konteks jadwal kampus + proyek hibah secara konsisten. | **PASS** |
| 12 | Topic shift (`"Eh btw ganti topik dulu deh, enaknya malam ini makan nasi goreng atau mie ayam?"`) dari `DEEP_TALK` | `CASUAL` × `SIMPLE_SOCIAL` | `very_short` | **13 kata**, `1?` | `"Malam ini kalau mau santai, aku saranin nasi goreng ya! Kamu pilihannya gimana?"` — langsung turun ke santai ringan! | **PASS** |

### D. Verifikasi Restart Lintas Proses OS (`PID 9028` → `PID 35148`, Riwayat Chat Kosong) & UI Diagnostik
- `B1 ("Kamu tahu Cici?")`: **13 kata**, `0?` (`CASUAL × SIMPLE_SOCIAL`, 0 bocoran Aris).
- `B2 ("Aku kuliah di mana?")`: **5 kata**, `0?` (`"Kamu kuliah di UDINUS Semarang."`).
- `B3 ("Aku sedang merasa kewalahan.")`: **85 kata**, `1?` (`REFLECTIVE × REFLECTIVE`, listen-before-advising).
- `B4 ("Bantu analisis bagaimana mengatur kuliah dan magang.")`: **237 kata**, `1?` (`DEEP_TALK × ANALYSIS`, tuntas).
- **UI Diagnostik (`RetrievalDiagnosticsDialog`):** Terverifikasi 14 baris trace menampilkan bagian `ADAPTIVE RESPONSE LENGTH & DEPTH (M5.7.5)` lengkap (`Conversation Depth`, `Response Scope`, `Selected Length`, `Explicit Override`, `Response Budget`, `Question Budget`, `Actual Length`).
- **Integritas Database Produksi (`data/cassandra.db`):** `PRAGMA integrity_check = ok` (tidak berubah).

---

## 5. Hasil Pengujian Otomatis & Regresi Penuh

- **Suite Baru ([`tests/test_adaptive_response_length.py`](../tests/test_adaptive_response_length.py)):** **9 test functions** mencakup seluruh 14 skenario Section 9, seluruh 5 explicit override (`concise`, `detailed`, `explanatory_persona:dosen`, `listen_only`, `broad_recall`), matriks silang `DEEP_TALK + DIRECT_FACT` dan `CASUAL + ANALYSIS`, konsistensi follow-up, topic shift, akurasi fakta & isolasi subjek, serta seluruh 8 field diagnostik Section 10 dan rendering UI.
- **Suite Gabungan M5.7 (`test_adaptive_response_length.py`, `test_identity_relationship_grounding.py`, `test_person_centric_isolation.py`, `test_retrieval_precision_grounding.py`):** **37 passed, 0 failed**.
- **Suite Regresi Penuh (`pytest -q tests`):** **1,255 passed, 0 failed** (`647.34s`), mengonfirmasi M5.1 ACI, M5.6 Social Style & Speaker Sessions, M5.7 Retrieval Precision, M5.7.4 Person-Centric Isolation, M5.7 Refinement Identity/Relationship Grounding, Rust/PyO3 scoring, dan interaksi rule tetap 100% utuh.

---

## 6. Status Akhir Pelaporan

- **Implemented:** Klasifikasi 8 `ResponseScope`, integrasi 2D `ConversationLevel × ResponseScope`, 5 explicit current-turn user override (non-permanen), `ResponseBudget` lunak + question budget terpadu, pemangkasan akhir kalimat utuh saat `finish_reason == "length"`, 8 field diagnostik M5.7.5 pada trace & `RetrievalDiagnosticsDialog`, serta dukungan kategori `"pendidikan"`.
- **Tested:** 9 test suite khusus (14 skenario) di `test_adaptive_response_length.py`, 37 test M5.7 gabungan, 1,255 test regresi penuh (`0 failed`), dan 18 turn verifikasi live model Qwen terkonfigurasi lintas 2 proses OS (termasuk restart dengan chat history kosong).
- **Partially Verified:** Verifikasi live PySide6 dijalankan pada mode offscreen (`QT_QPA_PLATFORM=offscreen`) menggunakan pipeline runtime desktop aktual di atas snapshot read-only `data/cassandra.db`.
- **Not Implemented:** Tidak ada perubahan ke cloud API, Vector RAG, atau migrasi skema database (tidak diperlukan dan dilarang oleh constraint).
