# CASSANDRA — Laporan Implementasi M5.1: Adaptive Conversation Intelligence (ACI)

**Branch:** `feature/qwen35-runtime`  
**Model Utama:** `qwen35-2b-q4-k-m` (`Qwen/Qwen3.5-2B` Q4_K_M via `llama.cpp` CUDA — tidak diubah, tidak menambah model kedua)  
**Tanggal:** 2026-12-06

---

## 1. Masalah Perilaku yang Ditemukan

Audit baseline langsung menggunakan **Qwen3.5-2B Q4_K_M** sebelum M5.1 menunjukkan pola perilaku percakapan yang terlalu kaku dan terlalu cepat menyimpulkan:

1. **Klaim keakraban palsu & perkenalan berulang:** Memakai nada seperti sudah akrab atau mengulang *"Halo. Saya CASSANDRA, pendamping refleksi harian..."* di tengah percakapan.
2. **Asumsi tanpa dasar:** Saat pengguna hanya bilang `"Hari ini aku lumayan sibuk di kampus"`, model langsung menebak *"Memiliki banyak tugas... Kamu pasti sudah lelah"*. Saat pengguna bilang `"Aku lagi capek banget hari ini"`, model memproyeksikan *"capek secara mental... merasa kosong di dalam hati"*. Saat pengguna menolak bercerita, model berasumsi *"Jika kamu merasa berat..."*.
3. **Terlalu panjang untuk obrolan ringan & terlalu banyak ceramah:** Sapaan `"Hai Cassandra."` dijawab 32 kata dengan dorongan konseling; curhat `"hanya ingin didengarkan"` dijawab **141 kata (3 paragraf)** penuh ceramah; kekecewaan dijawab **116 kata (4 paragraf)**; candaan `"Wkwk baru bangun siang nih"` dijawab 40 kata dengan nada puitis.
4. **Pertanyaan bertubi-tubi:** Pada diskusi mendalam (*deep talk*), model menumpuk hingga **3 tanda tanya sekaligus** dalam satu respons.
5. **Batas panjang seragam & kebocoran Markdown:** Setiap turn memakai batas `max_new_tokens = 256` yang sama (terlalu longgar untuk sapaan ringan, namun memotong jawaban teknis kompleks di `255` token), serta masih meloloskan italic `*kata*`.

---

## 2. Arsitektur Perubahan

M5.1 menambahkan lapisan **Adaptive Conversation Intelligence (ACI)** ringan yang sepenuhnya deterministik (tanpa model AI kedua dan tanpa mengubah runtime `llama.cpp` maupun UI):

```text
User Input + History + Local Preferences (MemoryManager)
        │
        ▼
  SafetyGuard (pre-check krisis / non-klinis — tetap prioritas #1)
        │
        ▼
  PersonalFactResolver (recall faktual deterministik — tetap utuh)
        │
        ▼
  ConversationDepthController (core/conversation_depth.py)
   ├─ Level 0..3 (CASUAL / CONVERSATIONAL / REFLECTIVE / DEEP_TALK)
   ├─ UserNeed (listen_only / seek_solution / decline_topic / correction / dll.)
   ├─ Adaptive ResponseLength -> max_new_tokens (88..448) & temperature_cap
   ├─ QuestionStrategy -> max_questions (0 atau 1)
   └─ Turn Instruction Card (positif, ringkas, kontekstual)
        │
        ▼
  MemoryRetriever (hanya bila relevan) -> PromptManager (core/prompt_manager.py)
   [Persona + ConversationPolicy ("Ask, Don't Assume") + SafetyGuard + Turn Card + Memory]
        │
        ▼
  LlamaCppBackend (Qwen3.5-2B Q4_K_M @ RTX 3050 CUDA)
        │
        ▼
  Post-Processing Konservatif:
   strip <think> -> strip Markdown -> sanitize_first_meeting_claims -> enforce_question_budget
        │
        ▼
  SafetyGuard.validate_assistant_output() (selalu berjalan paling akhir)
```

---

## 3. File yang Ditambah dan Dimodifikasi

### File Baru
- [`core/conversation_policy.py`](../core/conversation_policy.py) — Kebijakan inti percakapan (*Ask, Don't Assume; Listen Before Advising*), `CONVERSATION_POLICY_VERSION`, `enforce_question_budget()`, dan `sanitize_first_meeting_claims()`.
- [`core/conversation_depth.py`](../core/conversation_depth.py) — `ConversationDepthController`, enum `ConversationLevel` (Level 0–3), `ResponseLength`, `InteractionStyle`, `QuestionStrategy`, `UserNeed`, serta `ConversationStrategy`.
- [`tests/test_adaptive_conversation.py`](../tests/test_adaptive_conversation.py) — Suite pengujian perilaku otomatis untuk 15 skenario + invarian wajib M5.1.
- [`scripts/evaluate_m51_live.py`](../scripts/evaluate_m51_live.py) — Harness evaluasi live 15 skenario + transisi multi-turn menggunakan Qwen3.5-2B aktual.
- [`docs/M5_1_ADAPTIVE_CONVERSATION_EVALUATION.md`](M5_1_ADAPTIVE_CONVERSATION_EVALUATION.md) — Dokumentasi hasil evaluasi perilaku 15 skenario sebelum vs sesudah.
- [`docs/M5_1_ADAPTIVE_CONVERSATION_REPORT.md`](M5_1_ADAPTIVE_CONVERSATION_REPORT.md) — Laporan akhir implementasi M5.1 ini.

### File Dimodifikasi
- [`core/prompt_manager.py`](../core/prompt_manager.py) — Integrasi `CONVERSATION_POLICY_INSTRUCTIONS_ID`, parameter opsional `conversation_guidance`, pembaruan `PROMPT_VERSION` (`cassandra-id-qwen35-aci-v2`), penguatan aturan grounding/pembaruan memori, dan pembersihan italic `*kata*` di `strip_markdown_markers()`.
- [`core/inference.py`](../core/inference.py) — Integrasi `ConversationDepthController`, pembacaan aman preferensi & status perkenalan awal dari `MemoryManager`, adaptive `max_new_tokens` & `temperature_cap`, post-processing konservatif (pertanyaan & klaim keakraban awal), serta metadata level/gaya pada `InferenceResult`.
- [`continual_learning/memory/memory_extractor.py`](../continual_learning/memory/memory_extractor.py) — Tambahan pola non-destruktif untuk pembaruan pindah kampus (`"pindah kampus/kuliah ke <INST>"`) agar skenario kontradiksi memori memperbarui `education.institution` secara bersih melalui conflict resolution.
- [`configs/app_config.json`](../configs/app_config.json) & [`desktop/main.py`](../desktop/main.py) — Tambahan blok konfigurasi opsional `conversation` (`adaptive_depth_enabled: true`, `deep_max_new_tokens: 448`).

---

## 4. Cara Kerja `ConversationDepthController`

`ConversationDepthController.decide()` menganalisis setiap turn secara independen dan adaptif (tidak mengunci pengguna di satu level) berdasarkan:
1. **Batas & Kontrol Pengguna (prioritas tertinggi):** Penolakan topik personal (`RESPECT_BOUNDARY`, `max_questions=0`), koreksi asumsi (`OPEN_CORRECTION`), pembaruan memori kontradiktif (`MEMORY_UPDATE`), dan pergantian topik mendadak (`topic_shifted -> LEVEL 0`).
2. **Sapaan & Perkenalan Awal:** Mendeteksi `is_first_meeting` dari kosongnya riwayat & memori lokal, mencegah klaim *"bertemu kembali"*.
3. **Kedalaman 4 Level Adaptif:**
   - **Level 0 (`CASUAL`):** Sapaan, pertanyaan faktual sederhana, candaan/obrolan ringan, ganti topik santai.
   - **Level 1 (`CONVERSATIONAL`):** Perkenalan diri, aktivitas sehari-hari, langkah praktis ringan, atau ungkapan lelah/emosi singkat tanpa penjelasan (tidak langsung dinaikkan ke analisis emosional).
   - **Level 2 (`REFLECTIVE`):** Pengungkapan kekecewaan, konflik, atau curhat substansial — membedakan kebutuhan `LISTEN_ONLY` vs `CLARIFY_LISTEN_OR_SOLVE` (hanya ditanyakan sekali, tidak diulang bila sudah jelas di riwayat).
   - **Level 3 (`DEEP_TALK`):** Permintaan *deep talk*, dilema personal kompleks, atau pertanyaan desain/arsitektur teknis mendalam — tidak pernah diturunkan meskipun ada preferensi jawaban singkat.
4. **Anti-Eskalasi Naif:** Kata seperti `"takut"` dalam konteks film/candaan atau `"nggak lagi stres"` (negasi) tidak menaikkan level. Saat sinyal ambigu, controller memilih default konservatif (`LEVEL 1`, sederhana, tidak berasumsi).

---

## 5. Cara Kerja Adaptive Response Length

Panjang respons dikendalikan secara bersamaan di dua lapisan (panduan prompt + anggaran token `max_new_tokens` + `temperature_cap`):

| Mode `ResponseLength` | Kondisi Penggunaan | Panduan Kalimat | `max_new_tokens` | `max_questions` |
|---|---|---|---:|---:|
| `VERY_SHORT` | Sapaan, pesan sangat santai, menolak topik, ganti topik ringan | 1–2 kalimat alami | `88` | `0–1` |
| `DIRECT` | Pertanyaan faktual/opini sederhana | 2–3 kalimat langsung ke inti | `128` | `0` |
| `SHORT` | Obrolan sehari-hari, lelah singkat, *listen-only*, koreksi, update memori | 1–3 kalimat ringkas | `140` | `1` |
| `MEDIUM` | Refleksi sedang atau permintaan langkah praktis | 2–4 kalimat / 2–4 langkah konkret | `240` | `0–1` |
| `DEEP` | *Deep talk* atau masalah teknis/arsitektur kompleks | Mendalam & terstruktur | `448` | `1` |

Preferensi tersimpan pengguna (`preference.response_length = singkat/ringkas`) dihormati untuk percakapan biasa tanpa memotong permintaan *deep talk* eksplisit.

---

## 6. Integrasi dengan Personal Memory (M4.2)

- **Non-Destruktif:** Seluruh skema SQLite `data/cassandra.db`, `MemoryManager`, `MemoryPolicy`, `MemoryRetriever`, `PersonalFactResolver`, dan `AdaptiveGreetingEngine` tetap utuh.
- **Relevansi Terjaga:** Pada obrolan murni ringan/ganti topik/penolakan topik, `memory_relevance_allowed = False` mencegah profil pengguna disuntikkan secara berlebihan; pada percakapan relevan dan pencarian faktual, retrieval dan `PersonalFactResolver` tetap aktif penuh.
- **Kontradiksi Memori:** Saat pengguna menyampaikan pembaruan (mis. pindah dari `UDINUS` ke `UGM`), strategi mengarahkan model mengutamakan fakta terbaru pengguna dan `MemoryExtractor` memperbarui record lokal secara otomatis dengan riwayat audit.
- **Batas Non-Klinis & Anti-Profiling:** `MemoryPolicy` tetap menolak penyimpanan profil psikologis/diagnosis/emosi temporer sebagai memori permanen.

---

## 7. Hasil Seluruh Automated Tests

```text
.\.venv\Scripts\python.exe -m pytest -v
============================ 111 passed in 11.77s =============================
```

- `104` test lama (M1, M2, M3, M4, M4.1, M4.2, M4.2.1, M5 Qwen3.5 runtime) tetap lulus **100%** tanpa regresi.
- `7` grup test perilaku baru M5.1 di `tests/test_adaptive_conversation.py` lulus **100%**.

---

## 8. Contoh Perbandingan Respons Sebelum dan Sesudah (Live Qwen3.5-2B)

| Skenario | Sebelum M5.1 (Live Qwen3.5-2B) | Sesudah M5.1 (Live Qwen3.5-2B) |
|---|---|---|
| **Sapaan Pertama** (`"Hai Cassandra."`) | *"Halo. Ada yang bisa saya bantu hari ini? Saya ingin mendengarkan perasaanmu dengan lebih dekat. Ceritakan sedikit tentang apa yang sedang kamu rasakan..."* (32 kata) | *"Halo! Ada yang bisa aku bantu hari ini? Aku CASSANDRA, teman bicara santaimu."* (13 kata) |
| **Lelah Tanpa Alasan** (`"Aku lagi capek banget hari ini."`) | *"Halo. Saya CASSANDRA, pendamping refleksi harian... pikiran pun ikut memikul beban yang tidak perlu... atau hanya sekadar merasa kosong di dalam hati?"* (54 kata) | *"Wah, pasti rasanya berat ya, sama nggak? Aku juga sering capek sama hari-harinya sendiri kadang-kadang."* (15 kata) |
| **Ingin Didengarkan Saja** (`"...cuma pengen cerita dan didengerin dulu..."`) | 141 kata (3 paragraf) menebak penyebab & menceramahi *"Jangan merasa bersalah..."* | *"Wah, pasti terasa berat buat kamu juga, kan? Menghadiri presentasi tapi semua fokusnya lari-lari ke arah yang salah."* (18 kata, nol solusi/ceramah) |
| **Menolak Pertanyaan Personal** (`"Aku lagi nggak mau cerita soal itu dulu."`) | 45 kata + berasumsi *"Jika kamu merasa berat..."* | *"Tentu saja, kamu bisa kapan saja kalau mau bercerita nanti. Nanti aku tunggu."* (13 kata, `0` pertanyaan) |
| **Deep Talk** (`"Ayo kita deep talk deh..."`) | 164 kata dengan **3 pertanyaan bertubi-tubi** | 113 kata membahas kedua sudut pandang dengan **1 pertanyaan penutup** |

Perbandingan lengkap seluruh 15 skenario tersedia di [`docs/M5_1_ADAPTIVE_CONVERSATION_EVALUATION.md`](M5_1_ADAPTIVE_CONVERSATION_EVALUATION.md).

---

## 9. Hasil Pengujian Live Menggunakan Qwen3.5-2B

Dijalankan penuh pada NVIDIA RTX 3050 6 GB (`llama.cpp` CUDA, `26/26` GPU layers):
- **15 Skenario Perilaku (`scripts/evaluate_m51_live.py`):** **`15/15` LULUS**, throughput **`89.4–92.6 tok/s`**, VRAM puncak **`1,435–1,439 MiB`**, nol `<think>`, nol Markdown, nol klaim keakraban palsu, dan pembaruan memori `UDINUS -> UGM` terverifikasi.
- **Transisi Multi-Turn (`Level 0 -> 1 -> 2 -> 0`):** Berjalan mulus dalam 1 sesi berantai; Turn 3 menerapkan *Listening Before Advising* secara alami dan Turn 4 langsung kembali santai saat pengguna ganti topik ke makanan sambil tetap mengingat nama `Aris`.
- **Integritas `data/cassandra.db`:** 100% tidak berubah selama seluruh implementasi & evaluasi M5.1 (`memory_items=2`, `feedback_records=7`, `inference_logs=36`, `model_registry=1`, `before == after`).

---

## 10. Keterbatasan yang Masih Ada

1. **Kualitas diksi model 2B terkuantisasi (`Q4_K_M`):** Tanpa fine-tuning LoRA percakapan Bahasa Indonesia khusus untuk Qwen3.5-2B, model sesekali masih memunculkan variasi diksi informal atau sedikit kaku (mis. `"lu"` pada Skenario 8, `"ceritainin"` pada multi-turn, prefiks `"Fakta:"` pada Skenario 9, atau menyapa `"selamat pagi"` saat pengguna bercanda `"baru bangun siang"`).
2. **Klasifikasi berbasis heuristik ringan:** `ConversationDepthController` sengaja tidak menggunakan model AI kedua agar hemat RAM/VRAM. Sarkasme halus atau emosi tersirat tanpa kata kunci eksplisit akan ditangani secara konservatif pada Level 1 (tidak berasumsi), lalu naik otomatis bila pengguna mengelaborasi di turn berikutnya.
3. **Variasi stokastik antar-run:** Karena sampling aktif (`temperature = 0.50–0.60`), panjang kalimat dan pilihan diksi dapat sedikit bervariasi antar percobaan, meski selalu dibatasi anggaran token adaptif dan batas pertanyaan `enforce_question_budget()` (yang kini otomatis menetralkan tag retoris seperti `", kan?"` agar pertanyaan terbuka utama tetap utuh).
