# CASSANDRA M5.6 — Social Intelligence & Automatic Person Recognition Report

**Tanggal:** 2026-12-12  
**Branch:** `feature/qwen35-runtime`  
**Status:** **SELESAI & TERVERIFIKASI** (454 automated tests lulus, 110/110 live desktop checks lulus pada 3 proses OS terpisah dengan `Qwen3.5-4B Q4_K_M`, migrasi produksi `data/cassandra.db` skema v8 → v9 selesai dengan 0 baris hilang/berubah)  
**Rencana Implementasi:** [M5_6_IMPLEMENTATION_PLAN.md](M5_6_IMPLEMENTATION_PLAN.md) · **Laporan M5.5 Sebelumnya:** [M5_5_MULTI_USER_IDENTITY_REPORT.md](M5_5_MULTI_USER_IDENTITY_REPORT.md)

---

## 1. Root Cause Ketidaksesuaian Konsep M5.5

Implementasi M5.5 membangun fondasi isolasi data yang kuat (17 tabel pribadi berkolom `profile_id`, fungsi SQL `active_profile()`, trigger kepemilikan, dan `ProfileContext.bound()`), tetapi **menyatukan tiga konsep yang berbeda ke dalam satu `profile_id` akun aplikasi**:

1. **Siapa pemilik perangkat (Device Owner)**,
2. **Siapa yang sedang berbicara (Active Speaker)**, dan
3. **Ruang penyimpanan memori internal (Memory Ownership Boundary)**.

Akibatnya:
- Setiap kali membuka CASSANDRA di laptop pribadinya sendiri, pemilik (`Aris`, `user_aris`) dipaksa memilih akun lewat **Profile Picker** sebelum bisa mulai mengobrol.
- Orang lain (seperti teman/pasangan pemilik) diperlakukan sebagai **secondary account** atau **guest account** yang harus dipilih secara manual lewat menu *"Ganti pengguna"* atau flag `--profile`.
- Konfirmasi identitas mengganti kotak ketik obrolan dengan tombol mode akun, bukan klarifikasi percakapan alami.

**Perbaikan Konseptual M5.6:**  
CASSANDRA dikembalikan ke visi utamanya sebagai **pendamping pribadi lokal milik satu Device Owner** (`user_aris`) yang langsung terbuka untuk pemiliknya, mengenali lawan bicara melalui sinyal interaksi tanpa layar pemilihan akun, memisahkan **Identity Recognition ≠ Authorization**, dan mempertahankan seluruh isolasi database M5.5 secara internal di belakang layar.

---

## 2. Arsitektur Sebelum dan Sesudah Perubahan

### Sebelum (M5.5 — Multi-User Account Model)
```text
App Launch -> Mandatory Profile Picker -> Manual Account Switch (Owner / Secondary / Guest)
    -> profile_sessions.py -> 1 profile_id = Account + Speaker + Memory Boundary
```

### Sesudah (M5.6 — One Owner, Recognised People & Social Intelligence)
```text
App Launch -> Langsung buka sesi Device Owner (user_aris, evidence=launch)
    │
    ▼
Pesan Pengguna
    │
    ▼
ActiveSpeakerContext (core/speaker_identity.py)
    ├── Membaca klaim eksplisit ("Aku Cici"), koreksi ("Bukan, ini aku Aris"),
    │   serah terima ("Cici mau ngobrol sama kamu"), & konfirmasi persetujuan
    ├── Memakai PersonRegistry (continual_learning/person_registry.py)
    │   [Owner + orang yang setuju diingat + orang yang pernah disebut pemilik]
    ├── Memakai Confidence & Fusion (core/identity_signals.py)
    └── Menentukan ActiveSpeaker + SpeakerPermissions (Identity ≠ Authorization)
    │
    ▼
SpeakerSessionManager (desktop/speaker_sessions.py)
    ├── Mengikat profile_id internal ruang memori pembicara (user_guest bila belum setuju/unknown)
    ├── Memisahkan thread layar, mereset konteks engine, cache_prompt=false pada giliran pertama
    └── Mengunci tombol Memori/Monitoring/Feedback & tray bila speaker bukan pemilik terverifikasi perangkat
    │
    ▼
InferenceEngine -> Attribution (core/attribution.py) + ConversationStateTracker
                -> Social Profile (core/social_profile.py) + ConversationDepthController (ACI)
                -> ActiveIdentity Prompt Block (core/identity.py) + PromptManager (<= 2048 tok)
                -> Qwen3.5-4B Q4_K_M (llama.cpp CUDA)
                -> MemoryExtractor (menyimpan fakta + attribution_json hanya di ruang pembicara)
```

### Pemisahan Lima Konsep Utama
| Konsep | Implementasi Aktual |
| :--- | :--- |
| **1. Device Owner Identity** | Baris `owner` (`user_aris`) di `user_profiles`. Aplikasi selalu terbuka langsung sebagai pemilik. Hak administrasi (`administer`) dan pembacaan data terenkripsi (`sensitive_records`) hanya aktif pada bukti perangkat (`LAUNCH` atau tombol `DEVICE_CONFIRMATION`), bukan sekadar klaim teks. |
| **2. Person Registry** | `PersonRegistry` (`continual_learning/person_registry.py`) menyatukan pemilik, individu yang pernah mengobrol & menyetujui penyimpanan memori, serta individu yang hanya disebut pemilik (tanpa membuat ruang memori atau akun baru). |
| **3. Active Speaker Identity** | `ActiveSpeaker` (`profile_id`, `role`, `name`, `state`, `evidence`, `confidence`, `known_person_id`) + `ActiveSpeakerContext` (`core/speaker_identity.py`). Menjauh dari pemilik hanya mengurangi akses; bila ragu sistem bertanya secara alami lalu mengambil akses terendah (`UNKNOWN`). |
| **4. Conversation Attribution** | `StatementAttribution` (`core/attribution.py`) mencatat `speaker`, `speaker_id`, `subjects`, `stance` (`fact`/`opinion`/`conjecture`/`correction`), `basis` (`firsthand`/`hearsay`), `heard_from`, `about_time`, `said_at`, dan `speaker_confidence`. |
| **5. Adaptive Social Intelligence** | `core/social_profile.py` membaca preferensi gaya, panjang respons, bahasa, pronomina, `listening_first`, topik disukai/dihindari per orang, lalu mengintegrasikannya ke `ConversationDepthController` dan `PromptManager`. |

---

## 3. Modul dan File yang Dibuat, Diubah, dan Dihapus

### File Baru (M5.5 / M5.6)
- `continual_learning/user_profiles.py` — Ruang memori (`profile_id`), `SpeakerRole`, `SpeakerPermissions`, `ActiveSpeaker`, sesi percakapan, migrasi v8 & kolom v9, tinjauan kepemilikan.
- `continual_learning/person_registry.py` — `Person` dan `PersonRegistry` (penyatuan daftar pemilik, orang yang setuju diingat, dan orang yang disebut pemilik).
- `core/identity_signals.py` — `IdentityState`, `Modality`, `IdentityEvidence`, `IdentitySignal`, `FusedIdentity`, `fuse_identity_signals()`, serta kontrak/protocol future-ready untuk suara, kamera, biometrik, dan screen awareness (`IDENTITY_CAPABILITIES`).
- `core/speaker_identity.py` — Deteksi klaim identitas teks (`read_identity_claim`), serah terima, klarifikasi alami, persetujuan diingat, dan koreksi pembicara (`ActiveSpeakerContext`).
- `core/identity.py` — `ActiveIdentity`, `build_identity_block()`, proteksi pertanyaan tentang obrolan orang lain (`find_asked_about_person`, `other_person_privacy_reply`), penolakan baca vault tanpa bukti perangkat (`sensitive_data_reply`), dan koreksi sapaan (`enforce_active_addressee`).
- `core/attribution.py` — `StatementAttribution`, `Stance`, `Basis`, `find_clause_subject()`, `attribute_statement()`, `note_for()`.
- `core/social_profile.py` — Pembaca preferensi komunikasi per individu (`StyleStatement`, `TurnStyle`, `resolve_turn_style()`).
- `desktop/speaker_sessions.py` — `SpeakerSessionManager` (pengikatan sesi, pemisahan thread UI, reset konteks & `cache_prompt=false`, retraksi giliran salah pembicara, tombol konfirmasi pemilik).
- `desktop/ui/people_dialog.py` — `PeopleDialog` & `StoredDataDialog` khusus pemilik (*"Orang yang dikenal"*, izin, tinjauan kepemilikan, hapus data).
- `desktop/ui/speaker_badge.py` — `SpeakerBadge` indikator inisial pembicara aktif (ring solid bila tersimpan, garis putus-putus bila sementara/tidak disimpan).
- `scripts/verify_m56_social_identity_desktop.py` — Harness pengujian aplikasi desktop nyata 3 fase (`visit`, `crash`, `recovery`).
- `docs/M5_6_IMPLEMENTATION_PLAN.md` & `docs/M5_6_SOCIAL_INTELLIGENCE_REPORT.md` — Rencana & laporan akhir M5.6.
- Suite tes baru: `tests/test_user_profiles.py`, `tests/test_speaker_identity.py`, `tests/test_speaker_sessions.py`, `tests/test_attribution.py`, `tests/test_social_profile.py`.

### File Utama yang Dimodifikasi
- **Penyimpanan & Memori:** `continual_learning/experience_store.py`, `continual_learning/feedback_collector.py`, `continual_learning/memory/memory_manager.py`, `continual_learning/memory/longitudinal_memory.py`, `continual_learning/memory/memory_extractor.py`, `continual_learning/memory/memory_retriever.py`, `continual_learning/memory/interaction_rules.py`, `continual_learning/memory/narrative_context.py`, `continual_learning/memory/personal_fact_resolver.py`.
- **Inti Percakapan & Runtime:** `core/inference.py`, `core/prompt_manager.py`, `core/conversation_depth.py`, `core/conversation_state.py`, `core/adaptive_greeting.py`, `core/startup_manager.py`, `core/backends/base_backend.py`, `core/backends/llama_cpp_backend.py`, `rag/query_sanitizer.py`.
- **Desktop UI & Dokumentasi:** `desktop/main.py`, `desktop/ui/chat_panel.py`, `desktop/ui/memory_dialog.py`, `README.md`, `docs/M5_5_MULTI_USER_IDENTITY_REPORT.md`.
- **Skrip & Tes:** `scripts/benchmark_rust_vs_python.py`, `scripts/profile_memory_pipeline.py`, `tests/test_personal_fact_resolver.py`, `tests/test_startup_preloader.py`.

### Komponen M5.5 yang Dihapus pada M5.6
- `desktop/ui/profile_picker.py` (layar wajib pilih profil saat startup) — **dihapus**.
- `desktop/profile_sessions.py` — **diganti** oleh `desktop/speaker_sessions.py`.
- `desktop/ui/profile_dialog.py` — **diganti** oleh `desktop/ui/people_dialog.py`.
- Opsi CLI `--profile`, tombol/menu *"Ganti pengguna"*, penantian pilihan profil di `startup_manager.py`, dan tombol konfirmasi identitas yang menggantikan kotak ketik di `chat_panel.py` — **dihapus**.

---

## 4. Perubahan Database dan Hasil Migrasi (Skema v8 → v9)

Migrasi bersifat **100% aditif** (hanya menambah 6 kolom nullable tanpa menghapus atau mengubah baris lama; nilai `NULL` pada data lama bermakna *"tidak tercatat sebelum M5.6"*, bukan tebakan). Kolom internal `profile_id` dan trigger isolasi M5.5 dipertahankan utuh sebagai batas kepemilikan data.

| Tabel | Kolom Baru (v9) | Fungsi |
| :--- | :--- | :--- |
| `user_profiles` | `known_person_id TEXT`, `consented_at TEXT` | Menghubungkan ruang memori individu ke catatan kenalan pemilik & mencatat waktu persetujuan penyimpanan |
| `conversation_sessions` | `identity_evidence TEXT`, `identity_confidence REAL` | Mencatat bukti & tingkat keyakinan pengenalan pembicara sesi |
| `memory_items` | `attribution_json TEXT` | Menyimpan metadata `StatementAttribution` per fakta |
| `memory_episodes` | `attribution_json TEXT` | Menyimpan metadata `StatementAttribution` per episode cerita |

### Hasil Latihan & Migrasi Aktual `data/cassandra.db`
Migrasi dilatih terlebih dahulu pada salinan database (`m56_migration_rehearsal/cassandra_copy.db`), diverifikasi hash SHA-256 setiap kolom pada semua 26 tabel, kemudian dijalankan pada `data/cassandra.db` produksi lewat jalur inisialisasi aplikasi yang persis sama (`backup_before_migration` → `ExperienceStore` → `MemoryManager`):

| Pemeriksaan | Latihan (Salinan) | Produksi (`data/cassandra.db`) |
| :--- | :--- | :--- |
| **Skema Sebelum → Sesudah** | `v8 → v9` | `v8 → v9` |
| **Cadangan Otomatis Terverifikasi** | Identik byte-for-byte (`integrity_check = ok`) | `data/backups/cassandra_pre_v9_20261212_160732_446469.db` (`integrity_check = ok`, cocok 100% dengan pra-migrasi) |
| **Paritas Baris & Kolom Lama (26 Tabel)** | **0 baris hilang, 0 nilai lama berubah** | **0 baris hilang, 0 nilai lama berubah** |
| **`PRAGMA integrity_check`** | `ok` | `ok` |
| **`PRAGMA foreign_key_check`** | `0` error | `0` error |
| **Seluruh 6 Kolom v9 pada Data Lama** | Semua `NULL` (`true`) | Semua `NULL` (`true`) |
| **Profil Pemilik** | `user_aris` (`owner`, `Aris`, `is_active=1`) | `user_aris` (`owner`, `Aris`, `is_active=1`) |
| **Model Aktif & Rust Backend** | — | `qwen35-4b-q4-k-m` (`stable`), Rust PyO3 `active_backend = "rust"` |

---

## 5. Cara Kerja Person Registry dan Active Speaker Identity

1. **Startup Langsung sebagai Pemilik:** Saat aplikasi dibuka, `SpeakerSessionManager.start()` langsung membuka sesi `user_aris` dengan `evidence = IdentityEvidence.LAUNCH` (`confidence = 1.0`) tanpa Profile Picker.
2. **Person Registry Terpadu:** `PersonRegistry.people()` menyusun daftar individu:
   - Pemilik perangkat (`user_aris`),
   - Orang yang pernah berbicara dan secara eksplisit menyetujui untuk diingat (`user_profiles` aktif, dihubungkan non-destruktif ke `known_person_id`),
   - Orang yang hanya diceritakan pemilik di `memory_people` (tanpa ruang memori; penyebutan nama tidak pernah membuat akun/profil).
3. **Deteksi Sinyal Teks Sebelum Inferensi (`ActiveSpeakerContext.handle`):**
   - **Perkenalan eksplisit** (*"Halo, namaku Cici"*, *"Aku Cici"*) → speaker berpindah ke Cici; thread UI pemilik disembunyikan; konteks engine direset; permintaan pertama ke `llama-server` dikirim dengan `cache_prompt: false`.
   - **Belum ada data sebelum persetujuan:** Bila Cici belum punya ruang memori, ia berjalan di ruang sementara (`user_guest`) tanpa menyimpan baris apa pun ke SQLite sampai ia menjawab setuju pada pertanyaan persetujuan alami (*"boleh aku mengingat..."*).
   - **Penyebutan pihak ketiga** (*"Cici kemarin sakit"*) → **tidak** mengubah active speaker; Aris tetap pembicara aktif.
   - **Serah terima & klarifikasi alami:** *"Cici mau ngobrol sama kamu"* menandai mode tunggu (`ARRIVAL`); pada pesan berikutnya CASSANDRA bertanya natural *"Ini Cici yang sedang ngobrol denganku, ya?"* tanpa menampilkan layar pemilihan akun.
   - **Koreksi identitas:** *"Bukan, ini aku Aris"* langsung mengoreksi speaker dan, bila giliran tepat sebelumnya sempat tersimpan untuk pembicara yang salah, CASSANDRA menanyakan apakah pesan itu miliknya lalu menarik simpanan keliru tersebut (`retract_turn`).
   - **Identitas tidak diketahui:** *"aku bukan Aris"* tanpa menyebut nama menempatkan speaker sebagai `UNKNOWN` (`user_guest`), nol akses ke memori privat, nol penyimpanan.
4. **Identity Recognition ≠ Authorization (`SpeakerPermissions`):**
   - Pengenalan berbasis teks hanya merupakan sinyal klaim (`SELF_INTRODUCTION`), **bukan** verifikasi biometrik.
   - Klaim teks *"Bukan, ini aku Aris"* mengembalikan konteks obrolan pemilik, tetapi **tidak** membuka `administer` maupun `sensitive_records` (data terenkripsi vault seperti alamat rumah) sampai pemilik menekan tombol konfirmasi fisik perangkat *"Ini Aris"* (`DEVICE_CONFIRMATION`).
   - Tombol `Memori`, `Monitoring`, `Feedback`, dan item menu system tray data pribadi dinonaktifkan saat lawan bicara bukan pemilik terverifikasi perangkat.

---

## 6. Cara Conversation Attribution Bekerja

Modul `core/attribution.py` menganalisis setiap kalimat/klausa sebelum masuk ke `ConversationStateTracker` dan `MemoryExtractor`:

- **Pemisahan Pembicara vs Subjek (`find_clause_subject`, `split_by_subject`):**
  - Aris berkata: *"Cici kemarin sakit"* → `speaker = "Aris"`, `subjects = ("Cici",)`, `about_time = "kemarin"`, `stance = FACT`, `basis = FIRSTHAND`. Fakta tercatat pada subjek Cici di kartu konteks, tidak menjadi status sakit milik Aris, dan tidak mengubah pembicara menjadi Cici.
  - Cici (ketika menjadi active speaker) berkata: *"Aku kemarin sakit"* → `speaker = "Cici"`, `subjects = ("Cici",)`. Disimpan hanya pada ruang memori Cici (`profile_id` Cici), tidak pernah masuk ke ruang memori Aris.
  - Kalimat majemuk seperti *"Aku cerita ya, Cici mengambil jurusan Psikologi"* dipecah subjeknya sehingga jurusan Psikologi tidak salah disimpan sebagai jurusan pembicara.
- **Sikap & Sumber Informasi (`read_manner`):** Membedakan `FACT`, `OPINION` (*"menurutku"*), `CONJECTURE` (*"kayaknya"*, *"mungkin"*), dan `CORRECTION` (*"bukan ... tapi ..."*), serta `FIRSTHAND` vs `HEARSAY` (*"katanya"*, *"kata Budi"*).
- **Persistensi & Audit:** Diserialisasikan ke kolom `attribution_json` pada `memory_items` dan `memory_episodes` (data pra-M5.6 tetap `NULL`), dan ringkasan singkatnya (`note_for`) disertakan saat konteks memori disuntikkan ke prompt agar model membedakan fakta langsung vs kabar/dugaan.

---

## 7. Cara Social Intelligence Memengaruhi Prompt `Qwen3.5-4B`

1. **Ekstraksi & Penyimpanan Preferensi per Individu (`core/social_profile.py`):**
   - Membaca pernyataan gaya bicara per orang: panjang jawaban (`singkat`/`detail`), register (`santai`/`formal`), deskripsi gaya, bahasa balasan (`Inggris`, `Indonesia`, dll.), gaya pronomina (`gue-lo`, `aku-kamu`, `saya-Anda`, `netral`), `listening_first`, topik yang disukai (`preference.liked_topics`), topik yang dihindari (`preference.avoid_topics`), dan preferensi berbasis konteks topik (`preference.context.*`).
   - Pernyataan jangka panjang (`Scope.LASTING`) disimpan ke ruang memori masing-masing individu (`profile_id` terisolasi).
2. **Hierarki Prioritas Tanpa Stereotip (`resolve_turn_style`):**
   - Urutan kekuatan (terkuat lebih dulu): **(1) pesan saat ini → (2) percakapan yang sedang berlangsung (8 pesan terakhir) → (3) preferensi kontekstual topik → (4) preferensi tersimpan milik individu tersebut**.
   - **Nol stereotip:** Tidak ada preferensi yang diturunkan dari nama, hubungan, atau status pemilik. Jika preferensi individu belum diketahui (`is_known=False`), prompt secara eksplisit mengarahkan model untuk mengikuti gaya pesan saat ini tanpa menebak selera dari nama/hubungan.
3. **Injeksi Terbatas Token ke `PromptManager` & `ConversationDepthController`:**
   - `TurnStyle.guidance` dibatasi **maksimal 5 baris singkat** dan digabungkan dengan `ConversationDepthController` (M5.1 ACI) sehingga panjang jawaban, gaya bahasa, dan kontrol pertanyaan tetap adaptif per giliran.
   - `PromptManager.build_prompt()` menyisipkan `identity_block` (tanpa terpotong), `conversation_guidance`, `conversation_context` (dibatasi `<= 260` token), `memory_context` ruang pembicara aktif saja, serta instruksi `reply_language` eksplisit bila pembicara meminta bahasa non-Indonesia — seluruhnya tetap berada di bawah anggaran `max_prompt_tokens = 2048` (terukur maksimum `1,483` token pada uji desktop nyata).

---

## 8. Status Future-Ready: Voice, Camera, dan Screen Awareness

Seluruh fondasi antarmuka disiapkan di `core/identity_signals.py` **tanpa** menambah dependency berat, **tanpa** mengunduh model baru, dan **tanpa** membuka mikrofon, kamera, atau tangkapan layar:

- **`CaptureStatus` & `CaptureSource` (Protocol):** Kontrak perangkat mikrofon/kamera yang mewajibkan indikator status aktif yang terlihat pengguna.
- **`BiometricIdentifier` (Protocol):** Kontrak pengenalan suara (`Modality.VOICE`) dan wajah (`Modality.FACE`) lokal dengan `enroll(person, samples, consent=...)`, `forget(person)`, dan `identify(sample) -> Optional[IdentitySignal]`.
- **`ScreenContext` & `ScreenContextSource` (Protocol):** Kontrak konteks layar (`capture(requested_by_user=...)`) yang secara eksplisit **bukan** `IdentitySignal` (layar/aplikasi yang terbuka tidak pernah dianggap bukti identitas seseorang).
- **`fuse_identity_signals()`:** Penggabungan sinyal multi-sumber berbasis kepercayaan yang menolak sinyal non-teks tanpa `consented=True` dan menghasilkan `IDENTIFIED`, `PROBABLE`, `UNKNOWN`, atau `CONFLICTING` (tidak pernah memaksa satu identitas bila sinyal saling bertentangan).
- **`IDENTITY_CAPABILITIES`:** Secara eksplisit menyatakan status aktual di runtime:
  - `text`: `available`
  - `voice`: `not_implemented`
  - `camera`: `not_implemented`
  - `screen`: `not_implemented`

---

## 9. Hasil Tes Otomatis (`pytest`)

Dijalankan penuh melalui `.\.venv\Scripts\python.exe -m pytest -q`:

- **Total Lulus:** **`454 passed`**
- **Total Gagal / Skip:** **`0 failed`, `0 skipped`**
- **Durasi:** `132.71s (0:02:12)`
- **Cakupan:** Seluruh tes M1–M5.4.1 (runtime `Qwen3.5-4B`, Rust PyO3 & Python fallback, ACI, memori longitudinal, aturan interaksi, resolusi alias, conversation state) + seluruh tes M5.5 & M5.6 (`test_user_profiles.py`, `test_speaker_identity.py`, `test_speaker_sessions.py`, `test_attribution.py`, `test_social_profile.py`).

---

## 10. Bukti Real Desktop Testing

Dijalankan menggunakan skrip aplikasi desktop nyata pada 3 proses OS terpisah dengan `Qwen3.5-4B Q4_K_M` (`llama.cpp` CUDA, `ctx=4096`, `33/33` GPU offload, `~42.7–43.3 tok/s`, puncak VRAM `3,247 MiB`, Rust PyO3 `active_backend="rust"`) terhadap database terisolasi (`isolated.db`, tidak menyentuh `data/cassandra.db`):

```powershell
.\.venv\Scripts\python.exe scripts\verify_m56_social_identity_desktop.py --out <folder>
```

| Fase (Proses OS Terpisah) | Exit Code | Checks Lulus | Gagal | Giliran | HTTP Requests | Max Prompt Tokens | Ringkasan Skenario Terverifikasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`visit`** | `0` | **87 / 87** | 0 | 45 | 37 | `1,483` (`<= 2048`) | Buka langsung sbg pemilik tanpa Profile Picker; cerita tentang Cici tidak ganti speaker & tidak buat profil; aturan interaksi `"hey tayo" -> "aselole"`; preferensi detail Aris; Cici memperkenalkan diri -> UI pemilik hilang, tombol/tray privat terkunci, persetujuan diingat ditanyakan sebelum ada baris tersimpan; 0 kebocoran memori Aris di prompt & balasan Cici; preferensi singkat + `gue-lo` + ganti bahasa Inggris & kembali Indonesia; `cache_prompt=false` & `reused_tokens=0` saat pindah pembicara; interupsi balasan tengah jalan lewat tombol *"Ini Aris"*; serah terima + klarifikasi alami *"Ini Cici yang sedang ngobrol denganku, ya?"*; koreksi *"Bukan, ini aku Aris"* (klaim teks tidak membuka hak admin); orang tak dikenal (`UNKNOWN`) nol memori & nol penyimpanan; 3 ronde pergantian cepat; `PeopleDialog` & `StoredDataDialog`; collapse/expand floating bubble; `integrity_check = ok` & `foreign_key_check = []`. |
| **`crash`** | `77` (expected `TerminateProcess`) | **6 / 6** | 0 | 2 | 4 | `1,330` | Restart membuka langsung sebagai Aris; Cici kembali -> memori melukis & gaya `gue-lo` bertahan lintas restart tanpa kebocoran data Aris; proses dimatikan paksa di tengah generasi balasan. |
| **`recovery`** | `0` | **17 / 17** | 0 | 4 | 4 | `1,325` | Pasca crash, aplikasi kembali membuka sesi pemilik (`Aris`, bukan Cici) dengan percakapan kosong; DB utuh (`integrity_check = ok`, `foreign_key_check = []`); cerita & aturan Aris bertahan; cerita Cici tetap terisolasi. |
| **TOTAL** | — | **110 / 110** | **0** | **51** | **45** | `1,483` | **100% PASS, 0 turn gagal, VRAM kembali ke idle (`2 MiB`) setelah selesai.** |

---

## 11. Status Kematangan Fitur (Klasifikasi Eksplisit)

### Implemented and verified
- Startup langsung ke sesi Device Owner (`user_aris`) tanpa mandatory Profile Picker.
- Penghapusan konsep secondary/guest account picker, tombol/menu *"Ganti pengguna"*, dan flag `--profile`.
- `PersonRegistry` (pemilik + orang yang setuju diingat + orang yang disebut pemilik tanpa membuat profil otomatis).
- `ActiveSpeakerContext` berbasis teks: perkenalan eksplisit, serah terima, klarifikasi alami, alur persetujuan penyimpanan, koreksi pembicara, dan retraksi giliran yang salah simpan.
- Pemisahan `Identity Recognition ≠ Authorization` (`SpeakerPermissions`, penguncian UI/tray privat & vault terenkripsi dari klaim teks semata).
- `StatementAttribution` terintegrasi pada `ConversationStateTracker`, `MemoryExtractor`, `MemoryManager`, dan skema v9 (`attribution_json`).
- `core/social_profile.py` terintegrasi dengan `ConversationDepthController` (ACI) & `PromptManager` (preferensi per orang, konteks pesan saat ini menang, tanpa stereotip).
- Isolasi data 17 tabel (`profile_id`, `active_profile()`, trigger DB), `cache_prompt: false` lintas pembicara, `PeopleDialog` & `StoredDataDialog` khusus pemilik.
- Migrasi aditif `data/cassandra.db` v8 → v9 dengan cadangan terverifikasi & 0 kehilangan data.
- Stabilitas penuh pada `Qwen3.5-4B Q4_K_M` (`llama.cpp` CUDA) & Rust PyO3 (`auto`) + Python fallback.

### Implemented but not fully verified
- **Pengujian interaksi harian jangka panjang (multi-minggu) di `data/cassandra.db` produksi** dengan beberapa individu nyata selain skenario uji terisolasi (baru diverifikasi lewat skenario desktop terisolasi 3 fase + pemeriksaan read-only pasca-migrasi produksi).
- **Kualitas deteksi bahasa daerah/slang sangat tidak baku** untuk klaim identitas dan preferensi gaya di luar pola yang tercakup dalam 454 tes & 51 giliran desktop.

### Architecture prepared only
- `core/identity_signals.py`: protokol `CaptureSource`, `CaptureStatus`, `BiometricIdentifier`, `ScreenContext`, `ScreenContextSource`, `IdentitySignal`, `FusedIdentity`, serta algoritma `fuse_identity_signals()` (diuji unit untuk logika fusi sinyal sintetis, bukan input perangkat nyata).

### Not implemented
- **Voice-based speaker recognition** (pengambilan mikrofon, enrollment suara, ekstraksi embedding speaker lokal).
- **Visual/face identity recognition** (pengambilan kamera, deteksi & pengenalan wajah lokal).
- **Screen awareness** (tangkapan layar/jendela aktif & analisis konteks layar).
- **Autentikasi biometrik / PIN Windows Hello** (pengganti tombol konfirmasi perangkat *"Ini Aris"*).

---

## 12. Risiko dan Keterbatasan yang Masih Tersisa

1. **Teks bukan bukti identitas fisik:** Siapa pun yang duduk di depan laptop dapat mengetik *"Aku Aris"* atau *"Aku Cici"*. Sistem memitigasi risiko ini dengan menolak akses administrasi & data vault terenkripsi dari klaim teks saja, tetapi tidak memiliki kunci PIN/biometrik OS.
2. **Enkripsi database lokal:** Selain catatan sensitif yang dilindungi Windows DPAPI, file SQLite `data/cassandra.db` tidak terenkripsi penuh; keamanan fisik perangkat dan akun Windows tetap menjadi tanggung jawab pemilik (disarankan BitLocker + PIN Windows).
3. **Heuristik bahasa untuk klaim & atribusi:** `speaker_identity.py`, `attribution.py`, dan `social_profile.py` berbasis aturan deterministik yang konservatif; kalimat yang sangat ambigu atau metaforis bisa tidak terdeteksi atau memicu klarifikasi singkat (lebih aman memilih tidak menebak daripada salah mengatribusikan memori).
4. **Kompatibilitas mundur database:** Database `data/cassandra.db` kini berada pada skema v9 (hanya menambah kolom nullable; untuk rollback penuh ke kondisi tepat sebelum v9 tersedia cadangan terverifikasi `data/backups/cassandra_pre_v9_20261212_160732_446469.db`).
5. **Headroom RAM 12 GB:** Tetap patuhi batas guard `min_free_ram_mb: 512`, `min_free_vram_mb: 1600`, dan jalankan satu server `llama.cpp` saja per sesi sebagaimana tercatat di [M5_4_1_QWEN35_4B_PRODUCTION_MIGRATION.md](M5_4_1_QWEN35_4B_PRODUCTION_MIGRATION.md).
