# CASSANDRA — Laporan Audit & Pemulihan Fitur Identitas Pembicara dan Memori Pasca Migrasi Tauri 2

| Atribut | Nilai |
|---|---|
| **Project** | CASSANDRA — Local-First Multimodal Personal AI Companion |
| **Project Owner** | Aris |
| **Implementation Engineer** | Neon (Antigravity) |
| **Branch** | `feature/qwen35-runtime` (base commit `ffe45d6`) |
| **Model Utama (Tetap)** | `Gemma 4 E4B Q4_K_M — Full VRAM Text` (fallback: `Qwen3.5-4B Q4_K_M`, Vision: `Gemma 4 E4B Hybrid Vision`) |
| **Desktop Stack** | Tauri 2 + React + TypeScript + Python Local Loopback IPC (`127.0.0.1`, Bearer 256-bit) + SQLite |
| **Tanggal Laporan** | 2026-12-15 |
| **Status** | **SELESAI — Terverifikasi via 362 Tes Otomatis, Build Tauri 2 Release, & Instalasi Standalone Windows** |

---

## 1. Ringkasan Eksekutif 

Selama migrasi antarmuka desktop dari **Qwen + PySide6** ke **Gemma 4 E4B Full-VRAM + Tauri 2**, seluruh modul inti identitas sosial dan isolasi memori M5.6 / M5.6.2 sebenarnya tetap utuh di repository (`person_registry.py`, `speaker_identity.py`, `identity_signals.py`, `attribution.py`, `social_profile.py`, `social_memory.py`, `social_recall.py`, `user_profiles.py`), namun **terputus dari server IPC lokal (`core/local_api_server.py`) dan UI Tauri 2**.

Audit dan pemulihan ini menghubungkan kembali seluruh arsitektur identitas pembicara, atribusi pernyataan, isolasi memori lintas pembicara, manajemen **Orang (CRUD penuh)**, dan manajemen **Memori / Episode / Aturan Interaksi (CRUD penuh)** tanpa mengganti model utama Gemma 4 E4B, tanpa menambah panggilan LLM ekstra, tanpa mengubah desain *single-session companion* (Floating Bubble → Panel → Workspace), dan tanpa melakukan migrasi skema database yang merusak data produksi.

### Ringkasan Perbandingan Sebelum vs Sesudah Pemulihan

| Aspek | Kondisi Sebelum Pemulihan (Pasca Migrasi Tauri 2) | Kondisi Setelah Pemulihan |
|---|---|---|
| **Identitas Pembicara di Chat** | Pemilik (`owner`) diaktifkan sekali saat startup; input `"Hai Cassandra, aku Cici"` tidak pernah melewati `ActiveSpeakerContext`. | Setiap pesan melewati `SpeakerSessionService.before_send()` sebelum retrieval, inferensi, atau penyimpanan. |
| **Pengenalan Orang Dikenal** | Tidak mencocokkan nama dengan `PersonRegistry`; tidak ada klarifikasi ambiguitas atau penautan `LinkEvidence.SELF`. | Mencocokkan terhadap `PersonRegistry`, menanyakan konfirmasi tanpa membocorkan data pribadi, menautkan dengan status `SELF_CLAIMED_TEXT` (tidak pernah mengklaim biometrik). |
| **Isolasi Prompt & Memori** | Seluruh pesan sesi masuk ke `history` LLM yang sama; `profile_context` tidak diikat per request HTTP; `consolidate_current_session()` bisa menyimpan pesan tamu ke ringkasan pemilik. | Riwayat LLM diisolasi per pembicara (`get_isolated_history`), seluruh operasi retrieval/inferensi/ekstraksi/CRUD diikat via `profile_context.bound(...)`, dan konsolidasi sesi hanya mengambil pesan pemilik. |
| **Koreksi Identitas & Privasi** | Tidak ada retraksi turn salah atribusi maupun penanganan `"jangan bilang Aris"`. | Retraksi turn salah atribusi (`retract_turn`), izin diingat (`consent_question`), dan penolakan pencatatan (`keep_message=False`) pulih penuh. |
| **UI Indikator Pembicara** | Tidak ada indikator siapa yang sedang mengetik dan tombol konfirmasi pemilik. | `SpeakerBadge` tampil konsisten di Chat, Memory, dan People dengan status identitas jelas + tombol konfirmasi perangkat `Ini Aris`. |
| **Manajemen Orang (People)** | Read-only parsial (`memory_people` saja), tidak membaca profil pengunjung, menyamakan `verification_status` dengan `relationship_status`, nol fitur CRUD. | CRUD penuh (Tambah, Lihat Detail + Kunjungan + Riwayat Relasi, Edit, Kelola Alias, Konfirmasi/Koreksi Hubungan, Pisahkan Identitas, Kosongkan Memori, Hapus dengan konfirmasi), owner-gated, dan pemisahan tegas 3 status. |
| **Manajemen Memori (Memory)** | Tidak punya endpoint edit (`PATCH`), tidak terisolasi ke pembicara aktif, tidak menampilkan provenance/atribusi, tidak ada konfirmasi hapus. | CRUD penuh untuk Fakta (`POST`/`PATCH`/`DELETE`), Episode (`PATCH`/`DELETE`), dan Aturan Interaksi (`POST`/`PATCH`/`DELETE`), terisolasi per pembicara, menampilkan sumber + `StatementAttribution` + orang terkait, dan dilindungi `ConfirmDialog`. |

---

## 2. Temuan Audit Mendalam & Akar Masalah

### 2.1. P0 — Terputusnya Pipeline Identitas Pembicara di `core/local_api_server.py`
Pada aplikasi PySide6 sebelumnya, [desktop/speaker_sessions.py](file:///D:/Experiment%20Area/Project/CASSANDRA/desktop/speaker_sessions.py) (`SpeakerSessionManager`) memotong setiap pesan sebelum masuk ke `InferenceEngine`. Pada implementasi awal Tauri 2:
- `CassandraCoreRuntime.__init__()` (baris 326–328 sebelumnya) hanya memanggil `self.profile_context.activate(owner.profile_id, ActiveSpeaker.of(owner))` sekali saat startup.
- Tidak ada instansiasi `ActiveSpeakerContext`, `PersonRegistry`, `SocialMemory`, maupun `SocialRecall`.
- `_handle_chat_stream()` langsung meneruskan pesan mentah ke `engine.generate_reply(...)` tanpa `may_ask`, tanpa `keep_message`, dan tanpa context manager `profile_context.bound(...)` pada thread HTTP (`ThreadingHTTPServer`).

### 2.2. P0 — Risiko Kebocoran Riwayat & Konsolidasi Sesi Lintas Pembicara
- Karena aplikasi desktop mengusung desain *single companion session* (satu aliran chat aktif per peluncuran), mengambil `sess["messages"][-16:]` secara mentah untuk `history` LLM akan mencampur percakapan Aris ke prompt Cici (atau tamu lain) saat terjadi pergantian pembicara dalam sesi yang sama.
- `consolidate_current_session()` sebelumnya menggabungkan semua pesan `role == "user"` ke dalam `conversation_summaries` milik pemilik tanpa memfilter `speaker_profile_id` atau flag `is_visitor_message`.
- Ekstraksi pasca-turn dijalankan tanpa memeriksa apakah pembicara aktif memiliki ruang memori (`stores_memory` / `is_remembered`) dan apakah pesan boleh dicatat (`keep_message`).

### 2.3. P1 — Regresi Manajemen Orang & Pencampuran Status Verifikasi
- `GET /v1/people` sebelumnya hanya memanggil `memory_manager.longitudinal.list_people()`, sehingga:
  - Profil pengunjung/pembicara (`user_profiles`) yang memperkenalkan diri langsung tidak tampil.
  - Klaim hubungan dari pengunjung (`SocialMemory.state()`) dan riwayat verifikasi (`relationship_records`) tidak terlihat.
  - Field `verification_status` diisi salinan mentah `relationship_status`, sehingga **status relasi** (`active`/`ended`) tercampur dengan **status verifikasi hubungan** (`OWNER_CONFIRMED`, `SELF_CLAIMED`, `DISPUTED`) dan **status identitas pembicara** (`SELF_CLAIMED_TEXT`, `OWNER_LINKED`, `MENTIONED_ONLY`).
- Tidak ada otorisasi khusus pemilik (`can_administer`) pada endpoint `/v1/people`, serta tidak ada endpoint `POST`, `PATCH`, `DELETE`, manajemen alias, maupun aksi konfirmasi/pemisahan identitas.

### 2.4. P1 — Regresi Manajemen Memori, Provenance & Atribusi
- Endpoint `GET /v1/memory/items`, `GET /v1/memory/episodes`, dan `GET /v1/memory/rules` tidak memeriksa `can_open_personal_data` dan tidak mengikat `profile_context.bound(...)` ke pembicara aktif.
- Tidak ada endpoint `PATCH /v1/memory/items/{id}` (padahal `MemoryManager.update_memory()` sudah tersedia lengkap dengan validasi kebijakan dan audit `memory_history`).
- Tidak ada endpoint `PATCH`/`DELETE /v1/memory/episodes/{id}` maupun `POST /v1/memory/rules`.
- Payload memori tidak menguraikan `StatementAttribution` (`core/attribution.py`), `privacy_class`, `importance`, `associated_person`, maupun label sumber/provenance yang mudah dipahami pengguna.

---

## 3. Arsitektur Pemulihan

Untuk memulihkan seluruh perilaku PySide6 tanpa menarik dependensi Qt ke server Python headless, dibuat layanan [core/speaker_session_service.py](file:///D:/Experiment%20Area/Project/CASSANDRA/core/speaker_session_service.py) (`SpeakerSessionService`) yang menjadi jembatan langsung menuju seluruh modul M5.6 / M5.6.2 yang sudah teruji.

```mermaid
flowchart TD
    U["User Message (Tauri ChatView)"] --> API["POST /v1/chat/stream (local_api_server.py)"]
    API --> PRE["SpeakerSessionService.before_send()"]
    PRE --> SSE1["SSE Event: speaker (update SpeakerBadge UI)"]
    PRE --> DEC{"Local Deterministic Reply?\n(Klarifikasi / Consent / Privasi / Recall / Retraksi)"}
    DEC -- "Ya (0 LLM Call)" --> LOC["Stream local_reply -> Simpan pesan -> SSE done"]
    DEC -- "Tidak" --> BOUND["with profile_context.bound(session.profile_id, session.speaker)"]
    BOUND --> HIST["Isolated History (get_isolated_history per speaker)"]
    HIST --> ENG["InferenceEngine.generate_reply(Gemma 4 E4B Full-VRAM,\nActiveIdentity.load, may_ask, keep_message)"]
    ENG --> EXT{"keep_message AND\n(is_owner OR is_remembered)?"}
    EXT -- "Ya" --> MEM["MemoryExtractor.process_turn() di ruang speaker aktif"]
    EXT -- "Tidak (Tamu / Rahasia)" --> SKIP["Skip penulisan memory_items"]
    MEM --> AFT["SpeakerSessionService.after_turn() -> Visit log & followup"]
    SKIP --> AFT
    AFT --> DONE["SSE Event: speaker + done (message + optional followup_message)"]
```

### Invarian Non-Negosiasi yang Dijaga
1. **Model Utama Tetap Gemma 4 E4B Full-VRAM D3:** Tidak ada downgrade ke Qwen3.5-4B (Qwen tetap dipertahankan sebagai fallback; Gemma Hybrid Vision tetap dipertahankan untuk gambar).
2. **Nol Panggilan LLM Tambahan:** Deteksi identitas, klarifikasi ambiguitas, konfirmasi izin, penolakan privasi, dan retraksi turn berjalan deterministik 100% lokal.
3. **Single Companion Session Terjaga:** Tidak menambahkan tab multi-chat bergaya ChatGPT/Claude; mode jendela tetap Floating Bubble (`88×88`) → Floating Panel (`430×680`) → Full Workspace (`1220×820`) dengan sapaan pembuka otomatis.
4. **Tidak Pernah Mengklaim Verifikasi Biometrik:** Pengenalan dari pesan teks selalu dilabeli `SELF_CLAIMED_TEXT` / `Klaim Teks (Belum Terverifikasi Biometrik)`; konfirmasi pemilik tingkat perangkat dilakukan eksplisit melalui tombol `Ini Aris` (`POST /v1/speaker/confirm_owner`).
5. **PySide6 Fallback Utuh:** Tidak ada file legacy PySide6 yang dihapus atau dirusak.

---

## 4. Inventaris Perubahan File

### 4.1. Backend Python
| File | Status | Ringkasan Perubahan |
|---|---|---|
| [core/speaker_session_service.py](file:///D:/Experiment%20Area/Project/CASSANDRA/core/speaker_session_service.py) | **Baru** | Layanan thread-safe bebas Qt yang mengoordinasikan `ActiveSpeakerContext`, `PersonRegistry`, `SocialMemory`, `SocialRecall`, `ProfileContext`, riwayat terisolasi per pembicara, retraksi turn salah atribusi, persetujuan diingat, dan privasi `"jangan bilang Aris"`. |
| [core/local_api_server.py](file:///D:/Experiment%20Area/Project/CASSANDRA/core/local_api_server.py) | **Dimodifikasi** | Integrasi `SpeakerSessionService` pada startup, `_handle_chat_stream()`, `consolidate_current_session()`, `reset_companion_session()`, `shutdown()`, serta seluruh helper & route CRUD untuk Speaker, People, Memory, Episodes, dan Interaction Rules. |

### 4.2. Frontend Tauri 2 (React + TypeScript)
| File | Status | Ringkasan Perubahan |
|---|---|---|
| [apps/desktop-tauri/src/components/SpeakerBadge.tsx](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/SpeakerBadge.tsx) | **Baru** | Badge pembicara aktif (avatar inisial bergaya solid/dashed, status identitas, catatan penyimpanan, dan tombol konfirmasi perangkat `Ini Aris`). |
| [apps/desktop-tauri/src/components/ConfirmDialog.tsx](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/ConfirmDialog.tsx) | **Baru** | Modal konfirmasi in-app yang aman di WebView2 untuk semua aksi hapus/kosongkan/pisahkan identitas. |
| [apps/desktop-tauri/src/types.ts](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/types.ts) | **Dimodifikasi** | Menambahkan tipe `SpeakerView`, `StatementAttributionView`, `RelationshipOption`, `RelationshipHistoryItem`, `VisitItem`, `PeopleListResponse`, serta memperluas `MemoryItem`, `EpisodeItem`, `PersonItem`, `RuntimeStatus`, `CompanionSession`, dan `ChatMessageMeta`. |
| [apps/desktop-tauri/src/api.ts](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/api.ts) | **Dimodifikasi** | Menambahkan fungsi client API untuk speaker (`getCurrentSpeaker`, `confirmOwner`), People CRUD lengkap (termasuk alias & confirm/separate), Memory `updateMemory`, Episode `updateEpisode`/`deleteEpisode`, Rule `createRule`, dan event SSE `"speaker"`. |
| [apps/desktop-tauri/src/App.tsx](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/App.tsx) | **Dimodifikasi** | Sinkronisasi state `speaker` global & handler `handleConfirmOwner()` ke `ChatView`, `MemoryView`, dan `PeopleView`. |
| [apps/desktop-tauri/src/components/ChatView.tsx](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/ChatView.tsx) | **Dimodifikasi** | Menampilkan `SpeakerBadge`, menangani SSE event `speaker` dan `followup_message`, menampilkan label pembicara pada pesan tamu serta lencana `Identitas & Privasi Lokal`, dan panel konteks pembicara pada Inspector. |
| [apps/desktop-tauri/src/components/PeopleView.tsx](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/PeopleView.tsx) | **Dimodifikasi** | CRUD Orang penuh, pemisahan tegas 3 status (Hubungan, Verifikasi Relasi, Status Identitas), banner konfirmasi klaim hubungan, kelola alias inline, modal detail profil/kunjungan/riwayat relasi, izin ruang pembicara, proteksi akses pemilik, dan `ConfirmDialog`. |
| [apps/desktop-tauri/src/components/MemoryView.tsx](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/MemoryView.tsx) | **Dimodifikasi** | CRUD Fakta/Episode/Aturan penuh, modal edit inline untuk Fakta dan Episode, form tambah Aturan Interaksi, tampilan Orang Terkait + Sumber/Provenance + `StatementAttribution`, proteksi ruang memori untuk tamu belum diingat, dan `ConfirmDialog`. |

### 4.3. Pengujian Otomatis
| File | Status | Ringkasan Perubahan |
|---|---|---|
| [tests/test_tauri_identity_and_memory_restoration.py](file:///D:/Experiment%20Area/Project/CASSANDRA/tests/test_tauri_identity_and_memory_restoration.py) | **Baru** | Rangkaian uji end-to-end HTTP/SSE terhadap `CassandraCoreRuntime` & `create_api_server` mencakup seluruh Skenario Penerimaan A–I. |

---

## 5. Kontrak API yang Ditambahkan & Diperbaiki

Semua endpoint mewajibkan header `Authorization: Bearer <256-bit-token>` dan hanya terikat pada loopback `127.0.0.1`.

| Method & Endpoint | Status | Guard Akses | Fungsi |
|---|---|---|---|
| `GET /v1/speaker/current` | **Baru** | Auth | Mengembalikan `SpeakerView` pembicara aktif, status identitas, dan hak akses. |
| `POST /v1/speaker/confirm_owner` | **Baru** | Auth | Konfirmasi perangkat eksplisit bahwa Pemilik Perangkat (Aris) sedang mengetik. |
| `POST /v1/chat/stream` | **Diperbaiki** | Auth | Menjalankan `before_send()`, mengirim SSE `speaker`, respons lokal deterministik atau inferensi Gemma terikat `profile_context.bound(...)` dengan riwayat terisolasi, ekstraksi terkendali, dan `followup_message`. |
| `GET /v1/people` | **Diperbaiki** | Owner (`can_administer`) | Daftar terpadu `PersonRegistry` + `SocialMemory` dengan status relasi, verifikasi relasi, dan status identitas yang terpisah tegas. Mengembalikan `restricted: true` jika pembicara bukan pemilik. |
| `GET /v1/people/{id}` | **Baru** | Owner (`403` jika bukan) | Detail profil individu beserta fakta, `relationship_history`, dan `visits`. |
| `POST /v1/people` | **Baru** | Owner (`403` jika bukan) | Menambahkan orang baru beserta panggilan, alias, hubungan, disambiguator, dan fakta awal. |
| `PATCH /v1/people/{id}` | **Baru** | Owner (`403` jika bukan) | Mengedit data kontak (`memory_people`) dan/atau izin ruang pembicara (`memory_enabled`, `allow_self_delete`, `is_active`). |
| `POST /v1/people/{id}/aliases` | **Baru** | Owner (`403` jika bukan) | Menambahkan alias baru (opsional `set_as_preferred`). |
| `DELETE /v1/people/{id}/aliases?alias=...` | **Baru** | Owner (`403` jika bukan) | Menghapus alias tertentu dari profil orang. |
| `POST /v1/people/{id}/confirm` | **Baru** | Owner (`403` jika bukan) | Aksi `confirm` / `correct` hubungan (via `SocialMemory.owner_states`) atau `separate` (via `SocialMemory.owner_separates`). |
| `DELETE /v1/people/{id}?mode=delete\|erase_data` | **Baru** | Owner (`403`); tolak pemilik (`400`) | Menghapus orang beserta profil sekundernya secara aman, atau hanya mengosongkan memori pembicara (`mode=erase_data`). |
| `GET /v1/memory/items` | **Diperbaiki** | Speaker (`can_open_personal_data`) | Mengambil memori khusus ruang pembicara aktif beserta `source_label`, `attribution`, `associated_person`, `importance`, `privacy_class`. |
| `POST /v1/memory/items` | **Diperbaiki** | Speaker (`403` jika terkunci) | Menambah fakta manual ke ruang pembicara aktif (mendukung `detail` & `importance`). |
| `PATCH /v1/memory/items/{id}` | **Baru** | Speaker (`403` jika terkunci) | Mengedit nilai, kategori, detail, dan importance memori melalui `MemoryManager.update_memory()` (dengan validasi policy + audit `memory_history`). |
| `DELETE /v1/memory/items/{id}` | **Diperbaiki** | Speaker (`403` jika terkunci) | Menghapus memori di ruang pembicara aktif. |
| `GET /v1/memory/episodes` | **Diperbaiki** | Speaker (`can_open_personal_data`) | Mengambil episode cerita milik pembicara aktif. |
| `PATCH /v1/memory/episodes/{id}` | **Baru** | Speaker (`403` jika terkunci) | Mengedit topik, ringkasan, status, atau konteks belum selesai pada episode. |
| `DELETE /v1/memory/episodes/{id}` | **Baru** | Speaker (`403` jika terkunci) | Menghapus episode cerita. |
| `GET /v1/memory/rules` | **Diperbaiki** | Speaker (`can_open_personal_data`) | Mengambil aturan interaksi persisten milik pembicara aktif. |
| `POST /v1/memory/rules` | **Baru** | Speaker (`403` jika terkunci) | Membuat aturan interaksi persisten baru dari UI. |
| `PATCH /v1/memory/rules/{id}` & `DELETE /v1/memory/rules/{id}` | **Diperbaiki** | Speaker (`403` jika terkunci) | Mengaktifkan/menonaktifkan atau menghapus aturan interaksi pada ruang pembicara aktif. |

---

## 6. Pemisahan Status pada Manajemen Orang

Untuk memastikan tidak ada lagi kerancuan antara relasi sosial dan tingkat kepastian identitas, setiap entri di `GET /v1/people` dan [PeopleView.tsx](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/PeopleView.tsx) memisahkan tiga dimensi secara independen:

| Dimensi | Field API | Nilai Contoh | Makna |
|---|---|---|---|
| **1. Hubungan & Status Relasi** | `relationship_to_user`, `relationship_label`, `relationship_status` | `partner` (`Pasangan / Pacar`), `active` / `ended` | Jenis relasi sosial terhadap pemilik dan apakah relasi tersebut masih berlangsung. |
| **2. Verifikasi Hubungan** | `verification_status`, `verification_label` | `OWNER_CONFIRMED`, `OWNER_CORRECTED`, `SELF_CLAIMED`, `DISPUTED`, `OUTDATED`, `UNKNOWN` | Siapa yang menyatakan/mengonfirmasi relasi tersebut (`SocialMemory`). |
| **3. Status Identitas Pembicara** | `identity_verification_status`, `identity_verification_label` | `DEVICE_OWNER`, `OWNER_LINKED`, `SELF_CLAIMED_TEXT`, `UNLINKED_VISITOR`, `MENTIONED_ONLY` | Bukti penautan pembicara di perangkat — teks tidak pernah disebut verifikasi biometrik. |

---

## 7. Matriks Pengujian & Hasil Verifikasi Aktual

### 7.1. Rangkaian Acceptance Test Skenario A–I + Local API + Gemma Primary Runtime
Perintah:
```powershell
pytest tests/test_tauri_identity_and_memory_restoration.py tests/test_local_api_server.py tests/test_gemma_primary_runtime.py -v
```
Hasil aktual: **`14 passed, 0 failed` (14.81s)**

| Skenario / Tes | Status | Verifikasi Utama |
|---|---|---|
| **Test A** (`test_a_owner_identity_at_startup_and_chat`) | **PASS** | Startup aktif sebagai pemilik (`Aris`), `can_administer=True`, `ActiveIdentity` mengenali pemilik. |
| **Test B + I** (`test_b_and_i_known_person_cici_recognition_and_social_grounding`) | **PASS** | `"Hai Cassandra, aku Cici"` cocok dengan `PersonRegistry` → tanya konfirmasi deterministik (0 LLM call) → konfirmasi menautkan `SELF_CLAIMED_TEXT` (bukan biometrik), Device Owner tetap Aris, `ActiveIdentity.prompt_block` hanya memuat konteks sosial tersimpan tanpa membocorkan catatan rahasia Aris. |
| **Test C** (`test_c_strict_memory_and_consolidation_isolation`) | **PASS** | Sebelum izin: Cici diblokir dari `/v1/memory/items` & `/v1/people`. Setelah izin: memori Cici tersimpan eksklusif di `profile_id` Cici; memori Aris tidak terlihat Cici & sebaliknya; `"jangan bilang Aris"` menset `keep_message=False`; `consolidate_current_session()` hanya merangkum pesan Aris. |
| **Test D** (`test_d_speaker_switching_and_unknown_person`) | **PASS** | Pergantian Aris → tamu tak dikenal (`Bima`, konfirmasi 2 langkah dengan lock akses selama `is_uncertain`) → `POST /v1/speaker/confirm_owner` kembali ke Aris; riwayat prompt tetap terisolasi 100%; Bima ditolak `403` pada `POST /v1/people`. |
| **Test E** (`test_e_identity_correction_retracts_misattributed_turn`) | **PASS** | Fakta yang sempat salah tercatat ke Aris saat Cici mengetik berhasil diretraksi setelah koreksi identitas (`"Eh bukan, ini aku Cici"` → konfirmasi), tanpa merusak memori Aris yang sudah ada sebelumnya (`UDINUS Semarang`). |
| **Test F** (`test_f_people_crud_aliases_confirm_separate_and_status_separation`) | **PASS** | `POST`, `GET`, `GET /{id}`, `PATCH`, tambah/hapus alias, koreksi relasi, penolakan hapus Device Owner (`400`), hapus orang non-owner, dan pemisahan tegas ketiga status. |
| **Test G** (`test_g_memory_episode_and_rule_crud_with_provenance`) | **PASS** | Tambah, baca dengan provenance/atribusi, edit (`PATCH`), dan hapus Memori; edit & hapus Episode; buat, toggle, dan hapus Aturan Interaksi. |
| **Test H** (`test_h_persistent_memory_and_people_across_restart`) | **PASS** | Data orang, alias, relasi, fakta orang, memori personal, dan aturan interaksi tetap utuh setelah `runtime.shutdown()` dan cold restart `CassandraCoreRuntime` baru pada SQLite yang sama. |
| **Baseline Local API & Gemma Primary** (6 tes) | **PASS** | Auth Bearer 256-bit loopback-only, CRUD UI conversation store, profil primary Gemma 4 E4B Full-VRAM D3 + fallback Qwen3.5-4B, dan auto-fallback saat VRAM penuh. |

### 7.2. Rangkaian Regresi Modul Identitas & Memori Legacy
Perintah:
```powershell
pytest tests/test_speaker_identity.py tests/test_speaker_sessions.py tests/test_attribution.py tests/test_social_profile.py tests/test_social_memory.py tests/test_person_centric_isolation.py tests/test_automatic_person_registration.py tests/test_relationships.py -q
```
Hasil aktual: **`348 passed, 0 failed` (171.43s)** — nol regresi pada seluruh logika identitas, atribusi, profil sosial, isolasi, dan relasi yang ada sebelumnya.

### 7.3. Build Frontend, Binary Rilis Tauri 2 & Packaging Standalone
- **TypeScript + Vite Build:** `npm.cmd run build` di [apps/desktop-tauri](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri) → **0 error**, `dist/assets/index-9jCvLBXi.js` (`357.41 kB`) selesai dalam `3.83s`.
- **Tauri 2 Release Build:** `cargo build --release --offline --features custom-protocol` → **berhasil** (`2m 35s`), aset UI terbaru tertanam di binary rilis.
- **Instalasi Standalone Windows:** `scripts/package_standalone_windows.py desktop` → berhasil diperbarui di:
  - `C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe`
  - [dist/windows/CASSANDRA/CASSANDRA.exe](file:///D:/Experiment%20Area/Project/CASSANDRA/dist/windows/CASSANDRA/CASSANDRA.exe)
  - `C:\Users\muham\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\CASSANDRA\CASSANDRA.lnk`
  - `C:\Users\muham\OneDrive\Desktop\CASSANDRA.lnk`

### 7.4. Integritas Database Produksi & Kebersihan Proses
- `PRAGMA integrity_check` pada [data/cassandra.db](file:///D:/Experiment%20Area/Project/CASSANDRA/data/cassandra.db): **`ok`**
- `PRAGMA integrity_check` pada [data/rag_index.db](file:///D:/Experiment%20Area/Project/CASSANDRA/data/rag_index.db): **`ok`**
- Jumlah record produksi (metadata agregat, tanpa data percakapan): `user_profiles=2`, `memory_items=9`, `memory_people=1`, `memory_episodes=5`, `relationship_records=1`, `interaction_rules=0`, `conversation_summaries=2`.
- Proses yatim `llama-server.exe`: **`0` (`[]`)**.

---

## 8. Batasan Pengujian Otomatis, Catatan Sisa & Status Migrasi Database

### 8.1. Pengujian yang Belum Dapat Dijalankan Otomatis
- **Uji klik interaktif langsung pada jendela WebView2 Tauri 2 bersama live GPU inference Gemma 4 E4B:** Environment eksekusi saat ini tidak memiliki driver otomasi GUI WebView2 interaktif. Skenario A–I telah memverifikasi seluruh jalur HTTP/SSE, `SpeakerSessionService`, `ActiveIdentity.prompt_block`, isolasi SQLite, dan CRUD dengan stub deterministic pada `InferenceEngine.generate_reply`, sementara runtime Gemma 4 E4B D3 tervalidasi melalui `test_gemma_primary_runtime.py`.
- **Checklist Smoke Test Manual (Disarankan untuk Aris lewat shortcut `CASSANDRA.lnk`):**
  1. Buka aplikasi → pastikan Floating Bubble muncul dan membuka Panel Chat dengan `SpeakerBadge` bertuliskan **Aris · Pemilik Perangkat** serta sapaan pembuka.
  2. Ketik `"Hai Cassandra, aku Cici"` → pastikan muncul pertanyaan konfirmasi tanpa membocorkan memori Aris, lalu jawab `"Iya, aku Cici pacarnya Aris"` → pastikan `SpeakerBadge` berubah ke **Cici** (klaim teks) dan tombol **`Ini Aris`** muncul.
  3. Klik tab **People** saat Cici aktif → pastikan tampil layar akses terkunci; klik **`Ini Aris`** → pastikan daftar Orang terbuka dengan 3 badge status terpisah, lalu uji Tambah/Edit/Alias/Hapus pada satu entri dummy.
  4. Klik tab **Memory** → uji Edit (`PATCH`) dan Hapus dengan modal konfirmasi pada satu fakta dummy, lalu tutup & buka ulang aplikasi untuk memastikan perubahan tetap tersimpan.

### 8.2. Catatan yang Tersisa
- Sesuai desain *single companion session*, membuka ulang aplikasi memulai sesi baru dengan pembicara default kembali ke Pemilik Perangkat (Aris), sementara seluruh data orang, alias, riwayat verifikasi hubungan, memori personal, episode, dan aturan tetap persisten di `data/cassandra.db`.
- Pengenalan suara (voice biometrics) dan pengenalan wajah (vision identity) tetap berada di luar cakupan tahap ini.

### 8.3. Status Migrasi Database
- **Nol migrasi skema baru** dan **nol modifikasi terhadap data produksi**. Seluruh pemulihan menggunakan kembali skema SQLite M5.6 / M5.6.2 yang sudah ada di [data/cassandra.db](file:///D:/Experiment%20Area/Project/CASSANDRA/data/cassandra.db).
