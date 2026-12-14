# CASSANDRA — M6.7 General Knowledge & Personal Memory Integration Report

**Milestone:** `M6.7` (General Knowledge & Personal Memory Integration)  
**Branch:** `RAG` (HEAD `85921b0`, perubahan lokal siap review)  
**Model Utama:** `Qwen3.5-4B Q4_K_M` (`llama.cpp` CUDA, 99/99 GPU layers + `mmproj` offload pada RTX 3050 6 GB)  
**Text Embedding Provider:** `EmbeddingGemma-300M Q8_0` (CPU-only, dipertahankan utuh)  
**Personal Memory Canonical Store:** `data/cassandra.db` (`PRAGMA integrity_check = ok`, tidak diubah skemanya dan tidak dimigrasi ke Exa)  
**Voice Gate:** Terjaga 100% (belum memulai implementasi Voice)

---

## 1. Ringkasan Arsitektur Dua Domain Pengetahuan

M6.7 memperluas arsitektur **M6 Agentic Hybrid RAG** (tanpa mengganti Personal Memory RAG atau membuat klien HTTP baru) sehingga CASSANDRA mengelola dua domain pengetahuan yang saling independen sekaligus mampu menggabungkannya saat relevan:

1. **Personal Knowledge (`PERSONAL_MEMORY`):**
   - Tetap berpusat di `data/cassandra.db`, `PersonRegistry`, `MemoryRetriever`, `LongitudinalMemoryStore`, `ContextAssembler`, dan `PersonalFactResolver`.
   - Bekerja penuh secara lokal bahkan ketika pencarian internet dimatikan (OFF), dan **tidak pernah** dinonaktifkan saat External Search aktif.
   - Konten web eksternal tidak pernah menimpa atau masuk ke `MemoryExtractor` (`process_turn()` secara arsitektural mengabaikan `assistant_response`).
2. **General Knowledge (`EXTERNAL_WEB`, `LOCAL_KNOWLEDGE`, `MODEL_KNOWLEDGE`):**
   - Menggunakan Exa `/search` dan `/contents` untuk informasi terkini, berita, tren viral, pejabat publik saat ini, teknologi terbaru, dan riset ilmiah.
   - Menggunakan `MODEL_KNOWLEDGE` secara hemat tanpa panggilan Exa untuk definisi/konsep statis (seperti `"Apa itu machine learning?"`) kecuali verifikasi eksternal diminta.

---

## 2. File yang Dibuat & Dimodifikasi

### File Baru
- `rag/knowledge_router.py` — Classifier multi-sinyal 3-mode + `MODEL_KNOWLEDGE` (`KnowledgeRetrievalMode`, `KnowledgeSourceClass`, `classify_knowledge_domain()`), derivasi topik publik lokal bebas PII (`derive_public_topic_from_personal_context()`), perencana query Exa (`build_external_search_plan()`), serta evaluator kecukupan bukti anti-halusinasi (`evaluate_external_evidence_sufficiency()`).
- `tests/test_m67_general_and_personal_knowledge.py` — Suite uji regresi M6.7 mencakup seluruh skenario Personal Memory, General Knowledge, Anti-Hallucination, Hybrid Derivation, dan Keamanan.
- `docs/M6_7_GENERAL_AND_PERSONAL_KNOWLEDGE_REPORT.md` — Laporan implementasi dan validasi live ini.

### File Dimodifikasi
- `rag/agentic_orchestrator.py` — Integrasi `classify_knowledge_domain()`, derivasi topik publik dari memori personal/riwayat lokal (`_derive_local_public_topic()`), evaluasi kecukupan bukti sebelum menyusun blok prompt, label eksplisit `[SUMBER: EXTERNAL_WEB]` / `[SUMBER: LOCAL_KNOWLEDGE]`, guidance `[MODE HIBRIDA: PERSONAL_MEMORY + EXTERNAL_WEB]`, serta field diagnostik `knowledge_mode`, `knowledge_intent`, `source_classes`, `evidence_sufficiency`, dan `derived_public_topic`.
- `core/inference.py` — Klasifikasi domain awal sebelum `MemoryRetriever` (isolasi memori personal pada query `GENERAL_EXTERNAL` & `MODEL_KNOWLEDGE`; aktivasi wajib `PERSONAL_MEMORY` pada query `HYBRID_PERSONAL_AND_EXTERNAL`; pelabelan `PERSONAL_ONLY` / `PERSONAL_MEMORY` pada fast-path `PersonalFactResolver`; proporsionalitas panjang jawaban untuk fakta terkini sederhana vs riset mendalam).
- `core/prompt_manager.py` — Pelabelan sumber eksplisit `[SUMBER: PERSONAL_MEMORY]` dan `[SUMBER: LOCAL_KNOWLEDGE / EXTERNAL_WEB]` sambil menjaga pemisahan identitas subjek `DEVICE_OWNER` vs `PERSON` dan framing untrusted data.

---

## 3. Routing Pengetahuan Cerdas (3 Mode + Model Knowledge)

Seluruh tabel routing M6.7 Section 2 diverifikasi baik pada unit test maupun live desktop:

| Query Pengguna | Mode Routing (`knowledge_mode`) | Intent (`knowledge_intent`) | Sumber Utama (`source_classes`) | Outbound Exa |
|---|---|---|---|---|
| `"Aku kuliah di mana?"` | `PERSONAL_ONLY` | `personal_owner_recall` | `PERSONAL_MEMORY` | **0** |
| `"Siapa Cici?"` | `PERSONAL_ONLY` | `personal_person_recall` | `PERSONAL_MEMORY` | **0** |
| `"Apa yang pernah aku ceritakan tentang Cici?"` | `PERSONAL_ONLY` | `personal_person_recall` | `PERSONAL_MEMORY` | **0** |
| `"Lagu apa yang viral sekarang?"` / `"Musik apa yang lagi viral sekarang?"` | `GENERAL_EXTERNAL` | `viral_music_trend` | `EXTERNAL_WEB` | **Exa `/search`** (`freshness=168h`, `num=5`) |
| `"Siapa presiden Indonesia sekarang?"` | `GENERAL_EXTERNAL` | `current_public_figure` | `EXTERNAL_WEB` | **Exa `/search`** (`freshness=720h`) |
| `"Apa perkembangan terbaru AI?"` | `GENERAL_EXTERNAL` | `recent_tech_ai` | `EXTERNAL_WEB` | **Exa `/search`** |
| `"Apa itu machine learning?"` | `MODEL_KNOWLEDGE` | `static_concept` | `MODEL_KNOWLEDGE` | **0** |
| `"Apa hubungannya RAG dengan proyekku?"` | `HYBRID_PERSONAL_AND_EXTERNAL` | `hybrid_personal_concept` | `PERSONAL_MEMORY` + `EXTERNAL_WEB` (atau `MODEL_KNOWLEDGE` saat OFF) | Opsional saat ON |
| `"Cari penelitian terbaru tentang topik yang pernah kita bahas."` | `HYBRID_PERSONAL_AND_EXTERNAL` | `hybrid_personal_research` | `PERSONAL_MEMORY` + `EXTERNAL_WEB` | **Exa `/search`** (topik publik hasil derivasi) |
| `"Carikan penelitian terbaru tentang bidang yang sedang aku kerjakan."` | `HYBRID_PERSONAL_AND_EXTERNAL` | `hybrid_personal_research` | `PERSONAL_MEMORY` + `EXTERNAL_WEB` | **Exa `/search`** (topik publik hasil derivasi) |

---

## 4. Kebijakan Anti-Halusinasi & Privasi Hibrida

1. **Verifikasi Kecukupan Bukti Tren (`evaluate_external_evidence_sufficiency`):**
   - Menolak hasil kosong, hasil non-musik untuk pertanyaan lagu viral (`no_relevant_music_trend_evidence`), dan hasil usang (`> 365 hari` untuk tren viral -> `stale_trend_evidence_only`).
   - Ketika bukti tidak mencukupi, hasil bising dibuang (`exa_items = []`, `evidence_found = False`) dan model diberi instruksi abstensi ketat: *"Aku belum menemukan sumber terbaru yang cukup kuat untuk memastikan lagu yang sedang viral."*
   - Menegaskan bahwa urutan #1 hasil pencarian tidak otomatis membuktikan viralitas, dan membedakan `published_date` dari `retrieved_at`.
   - Ketika External Search **OFF**, model secara eksplisit dilarang memperlakukan pengetahuan parametriknya sebagai fakta terkini terverifikasi.
2. **Derivasi Topik Publik Bebas PII (`derive_public_topic_from_personal_context`):**
   - Untuk `"Carikan penelitian terbaru tentang bidang yang sedang aku kerjakan."`, CASSANDRA membaca konteks lokal Aris (`Teknik Informatika`, peran proyek hibah software engineering) lalu menurunkan query publik bersih: `"penelitian terbaru Computer Science Software Engineering"`.
   - Seluruh token pribadi (`Aris`, `UDINUS Semarang`, `Bengkel Koding`, `Cinta Dina Puspita`, `Cici`, `UNNES`) dihapus sebelum masuk `ExaSearchProvider` (yang juga menjalankan `QuerySanitizer` lapis kedua di batas provider).

---

## 5. Hasil Validasi Live Desktop Runtime (`Qwen3.5-4B` + Real `https://api.exa.ai`)

Dijalankan pada stack desktop aktual (`FloatingWidget` + `ChatPanel` + `ChatSessionController` + `InferenceEngine` + `MemoryRetriever` + `AgenticRagOrchestrator` + `Qwen3.5-4B Q4_K_M` 99/99 GPU layers + `mmproj`, VRAM terpakai `3,641 MiB` / bebas `2,362 MiB`) terhadap klon terisolasi `data/cassandra.db` dan endpoint live `https://api.exa.ai`:

| Uji | Query Live Desktop | Mode & Sumber | Outbound | Hasil | Ringkasan Bukti Aktual |
|---|---|---|---:|---|---|
| **P1** | `"Aku kuliah di mana?"` (Exa ON) | `PERSONAL_ONLY` (`PERSONAL_MEMORY`) | `0` | **PASS** | `"Kamu kuliah di UDINUS Semarang."` (`84.4 ms` fast-path; tag `PERSONAL_ONLY` / `PERSONAL_MEMORY` terverifikasi). |
| **P2** | `"Siapa Cici?"` (Exa ON) | `PERSONAL_ONLY` (`PERSONAL_MEMORY`) | `0` | **PASS** | `"Cici itu Cinta Dina Puspita, pacar kamu yang sedang kuliah Kesehatan Masyarakat di UNNES..."` — 0 kebocoran fakta Aris (`UDINUS`/`Bengkel Koding`). |
| **P3** | `"Cici kuliah di mana?"` (Exa **OFF**) | `PERSONAL_ONLY` (`PERSONAL_MEMORY`) | `0` | **PASS** | `"Cici kuliah di Universitas Negeri Semarang (UNNES)."` (`1.68 s`, 100% lokal). |
| **M1** | `"Apa itu machine learning?"` (Exa ON) | `MODEL_KNOWLEDGE` | `0` | **PASS** | Penjelasan konseptual ringkas dari pengetahuan model tanpa panggilan Exa. |
| **G1** | `"Musik apa yang lagi viral sekarang?"` | `GENERAL_EXTERNAL` (`EXTERNAL_WEB`, `sufficient`) | `1` | **PASS** | `3.90 s`, `5` sitasi real (Tokchart 14 Des 2026, Spotify Indonesia, Popbela, Medcom) — menyebutkan judul & artis nyata dari bukti beserta URL resmi. |
| **G2** | `"Siapa presiden Indonesia sekarang?"` | `GENERAL_EXTERNAL` (`EXTERNAL_WEB`, `sufficient`) | `1` | **PASS** | `3.96 s`, jawaban 1 kalimat ringkas `"Presiden Indonesia saat ini adalah Prabowo Subianto."` + URL resmi (`indonesia.go.id`, `presidenri.go.id`, `antaranews.com`), 0 kebocoran memori personal. |
| **G3** | `"Apa perkembangan terbaru AI?"` | `GENERAL_EXTERNAL` (`EXTERNAL_WEB`, `sufficient`) | `1` | **PASS** | `4.67 s`, `4` sitasi berita AI terkini 12–14 Des 2026 (`ayoai.id`, `aijen.id`, `voi.id`, `coolkas.com`) + URL sumber. |
| **H1** | `"Carikan penelitian terbaru tentang bidang yang sedang aku kerjakan."` | `HYBRID_PERSONAL_AND_EXTERNAL` (`PERSONAL_MEMORY` + `EXTERNAL_WEB`) | `1` | **PASS** | `4.02 s`, `6` memori lokal + `4` paper arXiv/Nature 2026 (`arxiv.org/abs/2610.19238`, `doi.org/10.48550/arxiv.2611.28298`, `doi.org/10.1038/s44488-026-00014-y`), **`leaked_personal_terms = []`**, memisahkan konteks magang Aris vs temuan riset baru secara jelas. |
| **H2** | `"Apa hubungannya RAG dengan proyekku?"` | `HYBRID_PERSONAL_AND_EXTERNAL` (`PERSONAL_MEMORY` + `EXTERNAL_WEB`) | `1` | **PASS** | `4.30 s`, menghubungkan konteks proyek hibah/asisten dosen Aris dengan dokumentasi RAG AWS/IBM/Google Cloud, **`leaked_personal_terms = []`**. |

- **Audit Privasi Global Live Session:** `global_personal_leaks = []` di seluruh 5 outbound query Exa; total estimasi biaya Exa seluruh sesi validasi = **`$0.035`** (`5` search calls).

---

## 6. Hasil Automated Regression Suite & Integritas

- **`tests/test_m67_general_and_personal_knowledge.py`:** **5 passed, 0 failed** (mencakup seluruh matriks routing Section 2, preservasi memori & isolasi subjek Aris vs Cici, offline mode, hybrid topic derivation zero-leak, anti-hallucination viral music empty/irrelevant/stale/multi-source, prompt-injection neutralization, dan `ask_every_time` gating).
- **Full CASSANDRA Regression Suite (`pytest -q tests`):**
  - **`1,292 passed in 377.15s (0:06:17)` — 0 failed, 0 errors.**
- **Integritas & Keamanan:**
  - `data/cassandra.db`: `PRAGMA integrity_check = ok` (0 modifikasi produksi).
  - `data/rag_secrets.json`: terenkripsi Windows DPAPI (`#1ceccdd002`, `health = (True, 'ok')`), gitignored, `plaintext_leak_hits = 0`.
  - Voice Gate: 100% terjaga (siap dievaluasi untuk tahap Voice berikutnya setelah review Owner).
