# CASSANDRA M6.1 — Local Embedding & Vector Index Report

**Milestone:** M6.1 — Local Embedding & Vector Index  
**Branch:** `RAG`  
**Project Root:** `D:\Experiment Area\Project\CASSANDRA`  
**Hardware Tested:** Windows 11, Intel 14-core / 20-thread CPU (`11.71 GB` usable RAM), NVIDIA RTX 3050 6 GB Laptop GPU  
**Runtime Stack:** Python `3.13.17`, SQLite `3.50.4`, `sqlite-vec v0.1.9`, signed `tools/llama.cpp/llama-server.exe` (`1.1.0-dev build 1 commit 59b716523`)  
**Benchmark Artifact:** `data/evaluations/m61_embedding_benchmark_results.json` (`m6.1-v3-hard-negatives-40q`)

---

## 1. Executive Summary & Empirical Winner Recommendation

Seluruh deliverables M6.1 telah selesai diimplementasikan dan diuji secara empiris pada hardware lokal aktual tanpa menyentuh `data/cassandra.db`, tanpa mengaktifkan Exa di produksi, dan tanpa mengubah model percakapan aktif (`Qwen3.5-4B Q4_K_M`).

**Temuan utama yang membuktikan pentingnya benchmark empiris (D2):**  
Hipotesis awal M6.0 berdasarkan leaderboard publik MTEB menempatkan `Qwen3-Embedding-0.6B` di posisi pertama. Namun hasil pengukuran langsung pada hardware 12 GB RAM dan dataset hard-negative Bahasa Indonesia + campuran ID-EN menunjukkan pemenang yang berbeda secara jelas:

1. **Rekomendasi Utama (Primary Default): `EmbeddingGemma-300M (Q8_0)`** (`ggml-org/embeddinggemma-300M-GGUF`, `318.14 MB`, `--pooling mean`, `--device none -ngl 0`)
   - **Akurasi seri #1 tertinggi:** Overall `Recall@1 = 0.975 (39/40)`, `Recall@3 = 1.000`, `MRR = 0.9875`, `NDCG@5 = 0.9908` (mengungguli `Qwen3-Embedding-0.6B` di `0.950` dan jauh di atas baseline FTS5 `0.800`).
   - **Pemisahan semantik paling tajam:** rata-rata margin `Top1 - Top2 = 0.2919` (+41% lebih tegas dibanding Qwen3 `0.2074` dan +54% dibanding BGE-M3 `0.1901`).
   - **100% pada Bahasa Indonesia santai/colloquial, hard-negative, mixed ID-EN, dan exact-term.**
   - **Paling ramah RAM 12 GB:** peak worker RSS hanya **`353.56 MiB`** (hemat **571 MiB** dibanding Qwen3 `924.63 MiB`, dan hemat **256 MiB** dibanding BGE-M3 `609.39 MiB`).
   - **Paling cepat di CPU:** `P50 = 65.41 ms`, `P95 = 76.91 ms` (**2.45x lebih cepat** dari Qwen3 `160.38 ms` dan **1.64x lebih cepat** dari BGE-M3 `107.50 ms`), throughput batch `13.02 docs/s`.
   - **0.0 MiB GPU VRAM delta** (zero dampak ke RTX 3050 6 GB).
   - **MRL 512d tanpa penurunan akurasi:** pemangkasan dimensi `768d -> 512d` mempertahankan `Recall@1 = 0.975` dan `MRR = 0.9875` (**0.0% degradasi** dengan penghematan ruang vektor 33%).
   - **Catatan lisensi (transparan):** menggunakan **Gemma Terms of Use** (aman dan sesuai untuk penggunaan personal lokal di CASSANDRA, bukan lisensi OSI MIT/Apache-2.0).

2. **Alternatif #2 (Jika Wajib Lisensi Permissive OSI): `BGE-M3 (Q8_0)`** (`ggml-org/bge-m3-Q8_0-GGUF`, `605.16 MB`, `MIT License`, `--pooling cls`)
   - Seri #1 akurasi keseluruhan (`Recall@1 = 0.975`, `MRR = 0.9875`, `NDCG@5 = 0.9908`), unggul `1.000` di parafrase formal Indonesia, `609.39 MiB` RSS, `107.50 ms` P50, `0.0 MiB` VRAM.

3. **Tidak Direkomendasikan sebagai Default pada 12 GB RAM: `Qwen3-Embedding-0.6B (Q8_0)`**
   - Mengonsumsi **`924.63 MiB` RSS** (menurunkan RAM bebas sistem hingga `1,256 MiB`), latensi CPU `160.38 ms` P50 / `205.34 ms` P95, dan akurasi native `1024d` sedikit lebih rendah (`0.950`, 2 miss) dibanding dua kandidat lain yang jauh lebih ringan.

---

## 2. Inventaris Model GGUF Terunduh & Verifikasi Integritas

Ketiga model resmi diunduh ke `models/gguf/embeddings/` (diabaikan Git via `.gitignore`) dan **100% lolos verifikasi ukuran byte serta SHA256 HuggingFace LFS**:

| Model Key | Repo HuggingFace Resmi | File GGUF | Ukuran | SHA256 (Verified vs HF LFS) | Pooling | Native Dims | MRL | Lisensi |
|---|---|---|---:|---|---|---:|---|---|
| `embeddinggemma-300m` | `ggml-org/embeddinggemma-300M-GGUF` | `embeddinggemma-300M-Q8_0.gguf` | 318.14 MB | `b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63` | `mean` | 768 | Ya | Gemma Terms |
| `qwen3-embedding-0.6b` | `Qwen/Qwen3-Embedding-0.6B-GGUF` | `Qwen3-Embedding-0.6B-Q8_0.gguf` | 609.54 MB | `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439` | `last` | 1024 | Ya | Apache-2.0 |
| `bge-m3` | `ggml-org/bge-m3-Q8_0-GGUF` | `bge-m3-q8_0.gguf` | 605.16 MB | `aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173` | `cls` | 1024 | Tidak | MIT |

Format prompt/tokenizer yang divalidasi langsung terhadap `/v1/embeddings` milik `llama-server.exe`:
- **EmbeddingGemma-300M:** query `task: search result | query: <q>`, dokumen `title: <title|none> | text: <text>`, `--pooling mean --embd-normalize 2`.
- **Qwen3-Embedding-0.6B:** query `Instruct: <task>\nQuery:<q>`, dokumen teks mentah (+ judul bila relevan), `--pooling last --embd-normalize 2`.
- **BGE-M3:** query & dokumen teks mentah, `--pooling cls --embd-normalize 2`.
- Seluruh output vektor terverifikasi **finite (tanpa NaN/Inf)** dan **unit L2 norm (`1.000000`)**.

---

## 3. Temuan Kritis Hardware: Kebocoran Konteks CUDA pada `-ngl 0`

Saat uji run pertama (`m6.1-v2`), flag `-ngl 0` saja **ternyata masih membuat `llama-server.exe` (build CUDA) menginisialisasi konteks driver CUDA di RTX 3050**, memakan:
- **+171 hingga +223 MiB GPU VRAM** secara tersembunyi, dan
- **+170 hingga +255 MiB CPU RSS tambahan** (buffer host pinned CUDA).

**Perbaikan di `rag/embedding_client.py`:** menambahkan flag `--device none` dan environment `CUDA_VISIBLE_DEVICES=""` khusus untuk proses worker embedding.

**Bukti sebelum vs sesudah perbaikan (diukur via `nvidia-smi` & `psutil`):**

| Model | RSS Sebelum (`-ngl 0`) | RSS Sesudah (`--device none -ngl 0`) | Penghematan RAM | VRAM Delta Sebelum | VRAM Delta Sesudah |
|---|---:|---:|---:|---:|---:|
| `embeddinggemma-300m` | 609.14 MiB | **353.56 MiB** | **-255.58 MiB** | +183.0 MiB | **0.0 MiB** |
| `bge-m3` | 790.72 MiB | **609.39 MiB** | **-181.33 MiB** | +171.0 MiB | **0.0 MiB** |
| `qwen3-embedding-0.6b` | 1,093.71 MiB | **924.63 MiB** | **-169.08 MiB** | +223.0 MiB | **0.0 MiB** |

Perbaikan ini menjaga **100% VRAM RTX 3050 6 GB** tetap bebas untuk LLM utama `Qwen3.5-4B Q4_K_M` sekaligus memangkas footprint RAM worker embedding secara signifikan.

---

## 4. Hasil Benchmark Empiris 3 Model (Dataset 40 Query Hard-Negative)

Dataset benchmark (`scripts/benchmark_m61_embeddings.py`, 100% data sintetis tanpa data privat produksi) terdiri dari:
- **Personal Memory Retrieval:** 25 memori sintetis dengan hard negatives (4 kampus berbeda untuk 4 individu berbeda, 3 rutinitas olahraga berbeda, 2 kebiasaan minuman berbeda, 4 catatan hardware berbeda, preferensi komunikasi berbeda) + **20 query**.
- **Local Knowledge Retrieval:** 8 dokumen sintetis lintas seluruh format target (**2 TXT, 2 MD, 2 PDF, 2 DOCX**, 14 chunk) dengan domain tumpang-tindih (RAG, SQLite, keamanan, evaluasi model, lab, hibah) + **20 query**.
- **5 kategori query:** `paraphrase` (8), `colloquial_id` / bahasa santai (8), `hard_negative` (10), `mixed_iden` campuran ID-EN (8), dan `exact` (6).

### 4.1 Perbandingan Performa, Sumber Daya & Akurasi Keseluruhan

| Metrik | FTS5 Lexical Only | **EmbeddingGemma-300M** | **BGE-M3** | **Qwen3-Embedding-0.6B** |
|---|---:|---:|---:|---:|
| **Overall Recall@1 (40q)** | 0.800 (32/40) | **0.975 (39/40)** | **0.975 (39/40)** | 0.950 (38/40) |
| **Overall Recall@3 / @5** | 0.950 / 1.000 | **1.000 / 1.000** | **1.000 / 1.000** | **1.000 / 1.000** |
| **Overall MRR** | 0.8808 | **0.9875** | **0.9875** | 0.9750 |
| **Overall NDCG@5** | 0.9107 | **0.9908** | **0.9908** | 0.9815 |
| **Personal Memory R@1 (20q)** | 0.600 (12/20) | **0.950 (19/20)** | **0.950 (19/20)** | 0.900 (18/20) |
| **Local Documents R@1 (20q)** | 1.000 (20/20) | **1.000 (20/20)** | **1.000 (20/20)** | **1.000 (20/20)** |
| **Avg Top1−Top2 Margin** | — | **0.2919** | 0.1901 | 0.2074 |
| **MRL 512d Overall R@1 / MRR** | — | **0.975 / 0.9875** | N/A | 0.975 / 0.9875 |
| **Worker Peak RSS RAM** | 0 MiB | **353.56 MiB** | 609.39 MiB | 924.63 MiB |
| **GPU VRAM Delta** | 0 MiB | **0.0 MiB** | **0.0 MiB** | **0.0 MiB** |
| **Cold Start + 1st Query** | — | **1,603.4 ms** | 1,877.2 ms | 1,630.1 ms |
| **Query Latency P50 / P95** | ~1 ms | **65.41 / 76.91 ms** | 107.50 / 135.56 ms | 160.38 / 205.34 ms |
| **sqlite-vec Search Avg** | — | **8.38 ms** | 9.86 ms | 9.58 ms |
| **Batch 25 Memori (Throughput)** | — | **1.92 s (13.02 docs/s)** | 4.04 s (6.19 docs/s) | 4.44 s (5.63 docs/s) |
| **Ingest 8 Dok (14 Chunks)** | — | **2.56 s** | 4.74 s | 4.36 s |
| **sqlite-vec vs NumPy Parity** | — | **20/20 (`1e-6`)** | **20/20 (`1e-6`)** | **20/20 (`1e-6`)** |
| **Idle Auto-Unload Verified** | — | **True** | **True** | **True** |

### 4.2 Breakdown Recall@1 per Kategori Query

| Kategori Query | Jumlah | FTS5 Lexical | EmbeddingGemma-300M | BGE-M3 | Qwen3-Embedding-0.6B |
|---|---:|---:|---:|---:|---:|
| `paraphrase` (parafrase formal ID) | 8 | 0.625 | 0.875 | **1.000** | 0.750 |
| `colloquial_id` (santai/slang ID) | 8 | 0.625 | **1.000** | 0.875 | **1.000** |
| `hard_negative` (disambiguasi ketat) | 10 | 0.900 | **1.000** | **1.000** | **1.000** |
| `mixed_iden` (campuran ID-EN) | 8 | 0.875 | **1.000** | **1.000** | **1.000** |
| `exact` (istilah/nama persis) | 6 | **1.000** | **1.000** | **1.000** | **1.000** |

### 4.3 Analisis Miss per Model

- **EmbeddingGemma-300M (1 miss, Rank #2):** pada query *"Kegiatan di luar jadwal perkuliahan reguler yang dilakukan pengguna di lingkungan kampus?"*, `mem_sport_futsal` (0.4831) muncul di atas `mem_owner_intern` (0.3840). Secara semantik wajar karena futsal bersama asisten lab dekat kampus memang aktivitas di luar jadwal kuliah; di M6.2 hybrid RRF bersama struktur kategori memori akan menyelesaikan kasus semacam ini.
- **BGE-M3 (1 miss, Rank #2):** pada query santai *"Minuman andalan pas begadang ngoding biar melek apa ya?"*, `mem_drink_matcha` (0.4495) sedikit mengalahkan `mem_hobby_coffee` (0.4400) karena kurang tajam menangkap konteks slang Indonesia *"begadang biar melek"*.
- **Qwen3-Embedding-0.6B (2 miss, Rank #2):** miss pada query kegiatan kampus di atas, ditambah pada *"Mengapa aplikasi kecerdasan buatan di perangkat pengguna tidak boleh boros ruang memori?"* di mana `mem_hw_ssd` (0.5051) mengalahkan `mem_hw_laptop` (0.4883) — tertukar antara *storage* SSD dan *RAM/VRAM*.

---

## 5. Validasi Pemisahan Database (`data/rag_index.db`) & `sqlite-vec`

### 5.1 Validasi `sqlite-vec` pada Windows 11 + Python 3.13.17
- Wheel `sqlite_vec-0.1.9-py3-none-win_amd64.whl` berhasil dipasang dan dimuat melalui `conn.enable_load_extension(True)` → `sqlite_vec.load(conn)` pada SQLite `3.50.4`.
- Virtual table `vec0` tervalidasi mendukung **dual `partition key`** (`profile_id TEXT partition key`, `domain TEXT partition key`) dengan `distance_metric=cosine`.
- `RagIndexStore` menjalankan startup self-check otomatis (`_run_sqlite_vec_self_check()`) sebelum mengaktifkan `SqliteVecBackend`; apabila ekstensi gagal dimuat, otomatis turun ke `NumpyCosineBackend` (`numpy_fallback`) tanpa error aplikasi.
- **Paritas Empiris:** pada 20 query personal real-vector untuk setiap model, `SqliteVecBackend` dan `NumpyCosineBackend` menghasilkan **`20/20` top-1 identik** dengan `max_abs_diff = 1e-6`.

### 5.2 Pemisahan `data/cassandra.db` vs `data/rag_index.db` & Live Revalidation
- **Zero cross-database foreign keys:** `data/rag_index.db` menyimpan `rag_schema_meta`, `rag_documents`, `rag_document_chunks`, `rag_document_chunks_fts` (FTS5), `rag_embeddings` (BLOB + metadata), dan `rag_vec_index` (`vec0`).
- **Live Revalidation (`revalidate_personal_candidates`):** setiap kandidat `personal_memory` dari `rag_index.db` diverifikasi langsung terhadap `data/cassandra.db`. Memori yang dihapus, diarsipkan, kedaluwarsa, atau berasal dari profil lain ditolak keras meskipun vektor stale masih ada di `rag_index.db`, dan vektor stale dapat di-prune otomatis tanpa menyentuh `cassandra.db`.
- **Rebuild & Delete Safety:** pengujian otomatis membuktikan `rebuild_vector_index()` dan penghapusan total file `rag_index.db` meninggalkan `data/cassandra.db` **100% utuh**.
- **Verifikasi `data/cassandra.db` produksi pasca seluruh benchmark & pengujian:**
  - `PRAGMA integrity_check = ok`
  - Jumlah baris tidak berubah sedikit pun (`memory_items=9`, `memory_people=1`, `memory_episodes=3`, `memory_threads=3`, `relationship_records=1`, `model_registry=1`, `inference_logs=294`).

---

## 6. Validasi Ingesti Dokumen Lokal (TXT, Markdown, PDF, DOCX)

Implementasi pada `rag/knowledge_ingestor.py` telah diuji pada file nyata untuk seluruh 4 format target:
- **TXT (`.txt`):** fallback decoding (`utf-8-sig`, `utf-8`, `cp1252`), normalisasi spasi/baris.
- **Markdown (`.md`, `.markdown`):** ekstraksi judul H1 & pemisahan section berbasis heading.
- **PDF (`.pdf`, via `pypdf 7.3.1`):** ekstraksi teks per halaman lengkap dengan metadata `page_number`.
- **DOCX (`.docx`, via `python-docx 1.2.0`):** ekstraksi heading, paragraf, judul core property, dan isi tabel.
- **Boundary & Change Detection:** menolak file di luar folder `data/knowledge/` (atau root eksplisit yang diizinkan owner), melewati dokumen tak berubah lewat `content_sha256`, memperbarui chunk + FTS5 + vektor secara atomik per dokumen saat file berubah, menghapus seluruh jejak saat dokumen dihapus, serta **fallback otomatis ke FTS5-only** saat worker embedding terblokir RAM guard.

---

## 7. Ringkasan Pengujian & Regresi

| Test Suite | Hasil | Catatan |
|---|---|---|
| `tests/test_m61_embedding_vector_index.py` | **5 passed, 0 failed** (`1.97s`) | Mencakup `sqlite-vec` vs `numpy_fallback`, isolasi `profile_id`/`domain`/`subject_id`, revalidation & delete safety `cassandra.db`, TXT/MD/PDF/DOCX + RAM-guard fallback, lazy load + `--device none -ngl 0` + micro-batching + idle auto-unload. |
| Full Regression (`pytest -q tests`) | **1,260 passed, 0 failed** (`427.36s`) | Seluruh milestone M1–M5.7.5 + M4.2 `test_hybrid_rag.py` + M6.1 lulus tanpa regresi. |
| Real Hardware 3-Model Benchmark | **3/3 selesai (`55s`)** | FTS5 baseline + EmbeddingGemma-300M + Qwen3-Embedding-0.6B + BGE-M3 pada `llama-server.exe` aktual. |

---

## 8. Batasan M6.1 & Status Implementasi Jujur

Seluruh batasan M6.1 dipatuhi penuh:
- Tidak ada panggilan Exa produksi yang diaktifkan.
- Tidak ada orkestrasi agentic yang diaktifkan di runtime chat produksi.
- Tidak ada modifikasi pada `data/cassandra.db` maupun model produksi `qwen35-4b-q4-k-m`.
- Tidak ada perubahan pada pipeline suara/voice.
- Belum ada `git commit` maupun `git push`.

### Implemented
- `rag/embedding_client.py` — `LlamaCppEmbeddingClient` (lazy load, `--device none -ngl 0`, `CUDA_VISIBLE_DEVICES=""`, RAM guard, idle auto-unload, safe micro-batching, stderr tail diagnostics, model profiles, MRL & L2 normalization).
- `rag/vector_store.py` — `RagIndexStore` terpisah (`data/rag_index.db`), `VectorIndexBackend`, `SqliteVecBackend`, `NumpyCosineBackend`, FTS5 document chunk search, `rebuild_vector_index()`, dan `revalidate_personal_candidates()`.
- `rag/knowledge_ingestor.py` — `LocalKnowledgeIngestor` (TXT, MD, PDF, DOCX), structure-aware overlapping chunker, boundary guard `data/knowledge/`, SHA256 change detection, RAM-guard fallback, serta `sync_personal_memories_to_rag_index()` read-only.
- `scripts/benchmark_m61_embeddings.py` — benchmark empiris 40 query hard-negative ID & mixed ID-EN.
- `tests/test_m61_embedding_vector_index.py` — unit & integration tests M6.1.

### Tested
- Instalasi & eksekusi `sqlite-vec v0.1.9`, `pypdf 7.3.1`, `python-docx 1.2.0` di Windows 11 + Python `3.13.17`.
- Benchmark empiris aktual 3 model GGUF di `llama-server.exe` (akurasi, margin, MRL 512d, latensi P50/P95, throughput, CPU RSS, `0.0 MiB` GPU VRAM, idle auto-unload, paritas `sqlite-vec` vs `numpy_fallback`).
- Full regression suite `1,260 passed, 0 failed` & `PRAGMA integrity_check = ok` pada `data/cassandra.db`.

### Partially Verified
- Pengujian live serentak saat `Qwen3.5-4B` sedang aktif melayani percakapan penuh di aplikasi desktop (RAM headroom co-residency secara empiris baru diukur saat worker embedding berjalan sendiri terhadap sisa RAM host ~2.3 GB; verifikasi co-residency penuh bersama LLM utama + `MemoryRetriever` hybrid fusion akan dilakukan pada M6.2).

### Not Implemented (Sengaja Ditunda ke M6.2–M6.4)
- Hybrid Personal Memory RAG integration ke `MemoryRetriever` & RRF fusion (M6.2).
- UI manajemen dokumen Knowledge Base di aplikasi desktop & integrasi Local Knowledge Retrieval ke pipeline chat (M6.3).
- Direct Exa REST API, DPAPI key storage, `QuerySanitizer` eksternal, dan Agentic RAG Orchestrator (M6.4–M6.5).
- Pembersihan 2 model embedding kandidat yang tidak dipilih dari `models/gguf/embeddings/` (menunggu keputusan final owner).

---

## 9. Keputusan yang Diminta Sebelum M6.2

Mohon konfirmasi untuk mengunci konfigurasi embedding sebelum masuk ke **M6.2 — Hybrid Personal Memory RAG**:

1. **Model Embedding Utama:** apakah menyetujui **`EmbeddingGemma-300M (Q8_0)`** sebagai default utama (atau memilih **`BGE-M3 (Q8_0)`** jika mengutamakan lisensi MIT)?
2. **Dimensi Vektor (jika memilih EmbeddingGemma-300M):** tetap di native **`768d`** atau aktifkan **MRL `512d`** (terbukti 0% penurunan akurasi pada benchmark dan hemat 33% ukuran indeks)?
3. **Kandidat Model Lain:** setelah pemenang dikunci, apakah 2 file GGUF kandidat lain (~1.21 GB) di `models/gguf/embeddings/` tetap disimpan sementara untuk arsip eksperimen atau dihapus?
