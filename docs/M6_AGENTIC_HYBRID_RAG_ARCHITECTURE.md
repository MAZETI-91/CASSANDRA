# CASSANDRA M6.0 — Agentic Hybrid RAG: Architecture Audit & Technical Design

- **Project:** CASSANDRA (Local-First Personal AI Companion)
- **Project Owner:** Aris
- **Implementation Partner:** Neon (Antigravity)
- **Active Git Branch:** `RAG` *(dibuat dari `development` yang telah mengintegrasikan `feature/qwen35-runtime` M5.2–M5.7.5; branch `main` tetap utuh sebagai production)*
- **Document Phase:** **M6.0 Architecture Audit & Technical Design (Read-Only Audit — Belum Ada Implementasi, Unduh Model, atau Migrasi DB)**
- **Date:** 2026-12-14

> **Prinsip Arsitektur Utama:**  
> **One Conversational Intelligence, Multiple Retrieval Tools, Unified Context Assembly.**  
> Mulai dari satu **Agentic RAG Orchestrator** yang terkontrol, mempertahankan seluruh fondasi M5.1–M5.7.5, dengan **SQLite sebagai Single Source of Truth**, **local-first**, tanpa cloud LLM dan tanpa cloud embedding.

---

## 1. Audit Existing Architecture

Audit langsung dilakukan pada source code aktual di `D:\Experiment Area\Project\CASSANDRA`, database produksi `data/cassandra.db` (mode read-only `mode=ro`), `configs/app_config.json`, biner `tools/llama.cpp/`, crate `rust/cassandra_memory_core/`, dan virtual environment `.venv`.

### 1.1 Active Model & Runtime Verification (Fakta Aktual di Disk & DB)

Tidak ada asumsi dari laporan lama—seluruh sumber diverifikasi langsung:

| Sumber Verifikasi | Temuan Aktual |
|---|---|
| `configs/app_config.json` (`model` & `llama_cpp`) | `model_id = "qwen35-4b-q4-k-m"`, `base_model = "Qwen/Qwen3.5-4B"`, `quantization = "Q4_K_M"`, `model_path = "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf"`, `context_length = 4096`, `n_gpu_layers = 99`, `tool_calling_enabled = false`, `max_tool_rounds = 3`. |
| `data/cassandra.db` (`model_registry`) | 1 model aktif (`active_status = 1`, `model_status = "stable"`): `qwen35-4b-q4-k-m`, SHA256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`. |
| Direktori `models/` di disk | Hanya `models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf` (`3,032,091,584` bytes / `2.82 GiB`). |
| `tools/llama.cpp/llama-server.exe` | Signed binary `version: 1.1.0-dev (build 1, commit 59b716523)` (Clang 18.1.8 Win AMD64), CUDA 12 (`ggml-cuda.dll`, `cublas64_12.dll`) + CPU backend (`ggml-cpu-alderlake.dll` dll.). **Secara natif sudah mendukung flag `--embeddings`, `--pooling {none,mean,cls,last,rank}`, `--embd-normalize`, `--reranking`, dan `--embd-gemma-default`.** |
| Catatan Model-Agnostic | Meski saat ini `qwen35-4b-q4-k-m` aktif, pengguna melakukan eksperimen model yang lebih besar. Seluruh desain M6 membaca model aktif secara dinamis dari `app_config.json` / `model_registry` dan **tidak boleh mengasumsikan VRAM bebas selalu 2.6 GiB**. |

### 1.2 Inventaris Komponen Aktual (Reuse vs Gap)

| Komponen | Lokasi Aktual | Status & Kapabilitas Saat Ini | Strategi di M6 |
|---|---|---|---|
| **SQLite Memory Storage** | `data/cassandra.db` (Schema v11, SQLite `3.50.4`, `enable_load_extension=True`) | 9 `memory_items`, 1 `memory_people`, 3 `memory_episodes`, 3 `memory_threads`, 1 `relationship_records`, 2 `user_profiles`, 22 `conversation_sessions`, 294 `inference_logs`. Guard kepemilikan per `profile_id` aktif via trigger SQLite + `active_profile()`. | **Pertahankan 100%** sebagai System of Record; zero destructive migration. |
| **SQLite FTS5** | `memory_items_fts`, `memory_longitudinal_fts` (`continual_learning/memory/memory_retriever.py`) | Pencarian leksikal cepat dengan BM25 + tokenisasi query ID/EN. | **Pertahankan & perluas** ke `rag_document_chunks_fts` untuk Domain B (Local Knowledge). |
| **Rust/PyO3 Core** | `rust/cassandra_memory_core/` + `core/rust_memory_backend.py` | Native PyO3 extension (`maturin 1.16.0`, Python 3.13.17) untuk `lexical_overlap_score_fields` dan `score_candidates_batch` dengan mode `auto/rust/python` + fallback Python terverifikasi. | **Pertahankan & perluas opsional** untuk RRF fusion + SIMD cosine fallback jika diperlukan. |
| **MemoryRetriever** | `continual_learning/memory/memory_retriever.py` | Pipeline 2 tahap (Stage 1 Candidate Retrieval → Stage 2 Context Assembly); sudah memiliki `MemoryRetrievalBackend` Protocol (*"allows plugging in vector/embedding search later"*). | **Jadikan adaptor Domain A** (`PersonalMemoryTool`) + tambah semantic leg pada Stage 1. |
| **ContextAssembler** | `continual_learning/memory/context_assembler.py` | Query intent & attribute analysis, strict 2-way subject isolation (`DEVICE_OWNER` ↔ `THIRD_PARTY_PERSON`), sensitive filtering (`medical`, `relationship_conflict`, `home_address`), directed relationships, 3-state knowledge separation, `RetrievalDiagnosticTrace`. | **Jadikan penjaga akhir tunggal (Unified ContextAssembler)** bagi seluruh 3 domain RAG sebelum prompt Qwen. |
| **HistoricalMemoryReconciler** | `continual_learning/memory/memory_reconciler.py` | Rekonsiliasi aman fakta historis (`DRY_RUN`, `SAFE_APPLY`, `REVIEW_REQUIRED`) dengan SAVEPOINT & idempotensi. | **Pertahankan** untuk menjaga kualitas data terstruktur Domain A sebelum diindeks vektor. |
| **Person Registry & Person Facts** | `continual_learning/person_registry.py`, `longitudinal_memory.py`, `fact_records.py`, `core/person_facts.py` | Canonical `person_id`, alias provenance, preferred reference, relasi terarah, status verifikasi (`OWNER_CONFIRMED`). | **Pertahankan penuh**; metadata `person_id` & `profile_id` wajib melekat pada setiap embedding Domain A. |
| **ConversationStateTracker** | `core/conversation_state.py` | Working state per percakapan (peran semantik, koreksi, speaker grounding) — tunggal, tidak diduplikasi. | **Pertahankan** untuk resolusi referensi follow-up sebelum perencanaan retrieval. |
| **ConversationDepthController** | `core/conversation_depth.py` + `core/conversation_policy.py` | 4 level ACI M5.1 + 8 `ResponseScope` M5.7.5 + 5 explicit overrides + `ResponseBudget` + question budget. | **Integrasikan** agar budget konteks & panjang jawaban selaras dengan kompleksitas query RAG. |
| **InferenceEngine** | `core/inference.py` | Menjalankan urutan: SafetyGuard → Speaker Privacy → `PersonalFactResolver` → `InteractionRuleEngine` → `LlamaCppBackend` (+ optional `ToolOrchestrator`) → Post-Safety. | **Tambahkan hook `AgenticRAGOrchestrator`** tepat pada tahap retrieval sebelum `PromptManager.build_prompt()`. |
| **ToolOrchestrator & ToolPolicy** | `core/tool_orchestrator.py` | **Sudah ada!** Validasi allowlist, JSON schema ketat, `MAX_TOOL_ROUNDS=3`, `parallel_tool_calls=False`, `ToolExecutionTrace` privacy-safe. Saat ini `tool_calling_enabled=false`. | **Perluas & pakai ulang** sebagai lapisan eksekusi tool terkontrol (bukan membuat ulang dari nol!). |
| **Existing `rag/` Package (M4.2)** | `rag/retrieval_router.py`, `rag/query_sanitizer.py`, `rag/search_provider.py`, `rag/document_processor.py`, `rag/source_ranker.py`, `rag/context_builder.py` | **Sudah ada scaffold lengkap!** `QuerySanitizer` sudah menarik nilai memori privat + alamat DPAPI + `MemoryPolicy` untuk stripping; `SearchProvider` abstrak (`DisabledSearchProvider` default); `ExternalContextBuilder` sudah menjaga sitasi URL/judul/tanggal. **Belum terhubung ke `InferenceEngine`** dan masih biner (`LOCAL_ONLY` vs `EXTERNAL_SEARCH` tanpa `LOCAL_KNOWLEDGE` atau `MULTI_SOURCE`). | **Upgrade langsung** menjadi fondasi M6.3–M6.5 (hindari duplikasi!). |
| **Windows DPAPI Vault** | `continual_learning/memory/sensitive_crypto.py` | Enkripsi lokal `CryptProtectData`/`CryptUnprotectData` per akun Windows tanpa dependency tambahan, fail-closed. | **Pakai ulang** untuk menyimpan API key Exa terenkripsi di lokal (nol plaintext key di repo/config). |
| **Diagnostik UI** | `desktop/ui/retrieval_diagnostics_dialog.py`, `monitoring_dialog.py`, `memory_dialog.py` | Menampilkan trace Stage 1 → Stage 2, isolasi subjek, relasi, M5.7.5 depth/scope/budget. | **Perluas di M6.6** untuk menampilkan domain RAG aktif, tool trace, sumber web/dokumen, & latensi per langkah. |

---

## 2. Current RAG Capability

Secara objektif, kemampuan RAG CASSANDRA saat ini berada pada **Tahap Structured + Lexical Personal RAG (Domain A saja)**:

- **Sudah kuat (Production-Ready):**
  - Retrieval terstruktur & leksikal untuk memori personal (`memory_items`, `memory_people`, Person Facts, `memory_episodes`, `memory_threads`, `relationship_records`) memakai SQLite FTS5 + Rust/PyO3 lexical scoring.
  - Attribute-aware retrieval precision (M5.7), strict 2-way subject isolation (M5.7.4), 3-state social knowledge grounding (M5.7 Refinement), dan adaptive response length/depth (M5.7.5).
  - Privacy sanitizer & kontrak provider eksternal M4.2 (`rag/query_sanitizer.py`, `rag/search_provider.py`, `rag/context_builder.py`) yang telah teruji unit test (`tests/test_hybrid_rag.py`).
- **Belum tersedia (Target M6.1–M6.6):**
  1. **Tidak ada semantic embedding retrieval:** Pertanyaan parafrase Bahasa Indonesia / campur ID-EN tanpa kecocokan kata persis (misalnya *"kegiatan kampus selain kuliah"* vs `"magang internal kampus Bengkel Koding"`, atau *"cedera yang dialami pasanganku"* vs `"fraktur kaki kanan dan dislokasi tangan kiri"`) masih bergantung pada kecocokan token leksikal/hint statis.
  2. **Tidak ada Local Knowledge Base RAG (Domain B):** Belum ada ingestion, parsing (PDF/DOCX/TXT/MD), chunking, indexing, maupun sitasi dokumen lokal.
  3. **Tidak ada External Web Search aktif (Domain C):** `hybrid_rag.external_search_enabled = false`, `provider = "none"`, dan `rag/` belum disambungkan ke `InferenceEngine`.
  4. **Tidak ada Multi-Source Hybrid Fusion & Agentic Orchestration:** Belum ada penggabungan evidence lintas Domain A + B + C, belum ada evaluasi kecukupan evidence, dan belum ada query refinement terkontrol.

---

## 3. Target Architecture

### 3.1 High-Level Architecture Diagram

```mermaid
flowchart TD
    User["User Input (PySide6 Desktop UI)"] --> Safety["SafetyGuard Pre-Check"]
    Safety --> FastGate["Fast Deterministic Gate (Speaker Privacy, PersonalFactResolver, InteractionRuleEngine)"]
    FastGate -->|Resolved Locally| ReplyOut["Final Response + Local Diagnostics UI"]
    FastGate -->|Needs Retrieval / LLM| Depth["ConversationDepthController (M5.1 + M5.7.5 Depth, Scope, Override, Budget)"]
    Depth --> State["ConversationStateTracker (Working Semantic Roles)"]
    State --> Orch["AgenticRAGOrchestrator (Single Orchestrator + AgentControlPolicy)"]

    Orch --> Plan["RetrievalPlanner (Tier 0 Direct vs Tier 1 Plan-and-Execute vs Tier 2 Gated Tool-Call)"]
    Plan --> Tools["Policy-Gated Retrieval Tool Registry (reuses ToolPolicy)"]

    subgraph DomainA["Domain A: Personal Memory RAG (Local SQLite)"]
        T_A["personal_memory_search"]
        A_Struct["Structured + Person Registry"]
        A_Lex["SQLite FTS5 + Rust/PyO3"]
        A_Vec["Local Vector Index (Profile-Partitioned)"]
        T_A --> A_Struct
        T_A --> A_Lex
        T_A --> A_Vec
    end

    subgraph DomainB["Domain B: Local Knowledge RAG (Local Files + SQLite)"]
        T_B["local_knowledge_search"]
        B_Ingest["Document Ingestion (PDF, DOCX, TXT, MD -> Chunks)"]
        B_Lex["FTS5 Chunk Index"]
        B_Vec["Vector Chunk Index"]
        T_B --> B_Lex
        T_B --> B_Vec
        B_Ingest -.-> B_Lex
        B_Ingest -.-> B_Vec
    end

    subgraph DomainC["Domain C: External Web RAG (Exa API — Opt-In)"]
        San["QuerySanitizer + Privacy Firewall (Strips PII, Memory, People, DPAPI)"]
        T_C1["exa_web_search"]
        T_C2["exa_fetch_content"]
        T_C3["exa_advanced_search"]
        San --> T_C1
        San --> T_C2
        San --> T_C3
    end

    Tools --> T_A
    Tools --> T_B
    Tools --> San

    A_Struct & A_Lex & A_Vec & B_Lex & B_Vec & T_C1 & T_C2 & T_C3 --> Fusion["Hybrid Fusion (RRF) + Deduplication + Conditional Local Reranker"]
    Fusion --> Eval["Evidence Sufficiency Evaluator (Coverage, Confidence, Stop/Refine <= 2 iter)"]
    Eval -->|Insufficient & Budget Left| Plan
    Eval -->|Sufficient / Stop| CtxAsm["Unified ContextAssembler (M5.7 Subject Isolation, Sensitivity Filter, Provenance, Token Budget)"]
    CtxAsm --> Prompt["PromptManager + Active Local Qwen (llama.cpp CUDA)"]
    Prompt --> Post["Post-Checks (Question Budget, Grounding, Citation Integrity, Safety)"]
    Post --> ReplyOut
```

### 3.2 Three Retrieval Domains & Strict Boundary Contract

Setiap evidence yang dikembalikan dari domain mana pun dinormalisasi menjadi kontrak tunggal `EvidenceItem` dengan metadata wajib:

| Field | Domain A (`personal_memory`) | Domain B (`local_knowledge`) | Domain C (`external_web`) |
|---|---|---|---|
| `domain` | `personal_memory` | `local_knowledge` | `external_web` |
| `evidence_id` | `memory_id` / `person_id:fact:i` / `episode_id` | `doc_id:chunk_idx` (SHA256 stabil) | `exa:<sha256(url)>` |
| `owner_profile_id` | Wajib `active_profile()` | `active_profile()` / `shared_local` | `public` |
| `subject_scope` | `DEVICE_OWNER` / `PERSON:<id>` | `DOCUMENT:<doc_id>` | `PUBLIC_WEB` |
| `provenance` | `OWNER_STATEMENT`, `PERSON_REGISTRY`, `explicit_user_save` | File path relatif, judul, halaman/heading, mtime, SHA256 | URL, title, `published_at`, `retrieved_at`, domain |
| `sensitivity_tags` | `medical`, `relationship_conflict`, `home_address`, `private_episode` | `local_private_doc` (tidak boleh keluar ke Exa!) | `public_web` |
| `outbound_policy` | **NEVER_LEAVE_DEVICE** | **NEVER_LEAVE_DEVICE** | Public sanitized query only |

### 3.3 Data Flow: Document Ingestion Pipeline (Domain B — Desain M6.1/M6.2)

```mermaid
flowchart LR
    Src["Local Files (PDF, DOCX, TXT, MD)"] --> Hash["SHA256 Fingerprinting + Change Detection"]
    Hash -->|Unchanged| Skip["Skip Re-Index"]
    Hash -->|New / Updated| Parse["Parser Layer (PySide6_Pdf / pypdf, python-docx, UTF-8 MD/TXT)"]
    Parse --> Meta["Metadata Extraction (doc_id, title, path, type, page/heading, mtime, profile_id)"]
    Meta --> Chunk["Structure-Aware Chunking (300-450 tokens, 15% overlap, preserve headings)"]
    Chunk --> SQLRec["SQLite System of Record (rag_documents, rag_document_chunks)"]
    SQLRec --> FTS["SQLite FTS5 Index (rag_document_chunks_fts)"]
    SQLRec --> Emb["Local Embedding Worker (CPU llama-server --embeddings, Lazy Load)"]
    Emb --> Vec["Rebuildable Vector Index (sqlite-vec vec0 + Rust/NumPy fallback)"]
```

- **Stabil & Non-Destruktif:** Setiap dokumen diidentifikasi oleh `doc_id` deterministik (`sha256(canonical_relative_path)`) + `content_sha256`. Pembaruan file mengganti chunk lama secara atomik dalam satu transaksi SQLite tanpa menyentuh tabel memori personal.
- **Catatan Dependensi Parser:** `PySide6_Pdf` sudah terpasang di `.venv`, namun untuk parsing teks PDF headless/CLI yang andal di worker thread, `pypdf` (pure Python, ringan, tanpa native build) + `python-docx` (pure Python + `lxml`) menjadi kandidat terbersih saat implementasi M6.1/M6.2.

### 3.4 Sequence Diagram: Multi-Source Agentic RAG Query

Contoh: *"Bandingkan perkembangan terbaru Agentic RAG dengan arsitektur CASSANDRA saat ini."*

```mermaid
sequenceDiagram
    participant U as User (PySide6 UI)
    participant IE as InferenceEngine
    participant CD as ConversationDepthController
    participant RO as AgenticRAGOrchestrator
    participant PM as PersonalMemory + LocalDocs
    participant QS as QuerySanitizer
    participant EXA as Exa Search API (Opt-In)
    participant CA as Unified ContextAssembler
    participant LLM as Local Qwen (llama.cpp CUDA)

    U->>IE: "Bandingkan perkembangan terbaru Agentic RAG dengan arsitektur CASSANDRA saat ini."
    IE->>CD: decide() -> depth=DEEP_TALK, scope=ANALYSIS, budget=DEEP
    IE->>RO: orchestrate(query, strategy, profile_context)
    RO->>RO: Build RetrievalPlan (domains=[PERSONAL_MEMORY, LOCAL_KNOWLEDGE, EXTERNAL_WEB], max_iter=2)
    RO->>PM: Search local docs/memory for CASSANDRA architecture
    PM-->>RO: Local evidence (M5.7 retrieval, ContextAssembler, Rust/PyO3, SQLite)
    RO->>QS: sanitize(public_subquery="perkembangan terbaru Agentic RAG", private_terms=collect_private_values())
    QS-->>RO: safe_for_external=True, sanitized="perkembangan terbaru Agentic RAG 2026"
    RO->>EXA: exa_web_search(query, num_results=4, highlights=True, startPublishedDate=recent)
    EXA-->>RO: Public web results (URL, title, published_at, highlights)
    RO->>RO: Hybrid RRF Fusion + Deduplication + Evidence Sufficiency Check (Sufficient -> Stop)
    RO->>CA: assemble_unified_context(personal, local_docs, web_evidence, budget, isolation_rules)
    CA-->>IE: Grounded multi-source context + citations + RetrievalDiagnosticTrace
    IE->>LLM: Single grounded generation call (local CUDA, 0 personal data leaked)
    LLM-->>IE: Grounded comparison citing local docs & Exa URLs
    IE-->>U: Response + Visible Web Source Badge + Local Diagnostics Trace
```

---

## 4. Local Embedding Model Comparison

### 4.1 Kriteria Evaluasi Khusus Perangkat Keras & Bahasa

Target utama: Bahasa Indonesia, Bahasa Inggris, campur ID-EN (*"proyek hibah di Bengkel Koding"*, *"trade-off arsitektur SQLite"*), pencarian percakapan pendek & chunk dokumen panjang, 100% lokal tanpa cloud API, **berjalan di CPU (`-ngl 0`) pada Intel 14-core / 20-thread agar 0 MiB VRAM GPU dipakai dan tidak mengganggu Qwen di RTX 3050 6 GB**.

### 4.2 Tabel Perbandingan Kandidat Embedding Lokal

| Model | Params | Dimensi (MRL) | Context | MTEB Multilingual / Retrieval | Ukuran GGUF (Q4_K_M / Q8_0) | Estimasi RAM CPU (`llama-server -ngl 0`) | Estimasi Latensi 1 Query (14-core CPU) | Format & Integrasi | Lisensi |
|---|---|---|---|---|---|---|---|---|---|
| **`Qwen3-Embedding-0.6B`** | `600M` | `1024` (MRL → `512` / `256`) | **32,768** | **~64.33** (MTEB Multiling v2; sangat kuat ID & ID-EN) | `~395 MB` / `~639 MB` | `~520–780 MB` | `~35–70 ms` | GGUF (`llama-server --embeddings --pooling last`), ONNX, SafeTensors | **Apache 2.0** |
| **`EmbeddingGemma-300M`** | `308M` | `768` (MRL → `512` / `256`) | `2,048` | **~61.15** (MTEB Multiling v2; kuat lintas bahasa) | `~200 MB` / `~315 MB` | **`~320–450 MB`** | **`~15–35 ms`** | GGUF (**dukungan natif `--embd-gemma-default` di `llama-server.exe` kita!**), ONNX | Gemma Terms (open weights lokal) |
| **`BAAI/bge-m3`** | `567M` | `1024` (dense; sparse/ColBERT hanya via PyTorch/ONNX) | `8,192` | **~63.0** (sangat teruji di MIRACL Indonesian) | `~415 MB` / `~605 MB` | `~540–760 MB` | `~35–65 ms` | GGUF (`llama-server --embeddings --pooling cls`), ONNX, SafeTensors | **MIT** |
| **`nomic-embed-text-v2-moe`** | `475M` total (`305M` aktif) | `768` (MRL → `256`) | `512` *(pendek)* | **~65.8** MIRACL multilingual | `~330 MB` / `~505 MB` | `~450–620 MB` | `~20–40 ms` | GGUF (`llama-server --embeddings`), SafeTensors | **Apache 2.0** |
| **`intfloat/multilingual-e5-small`** | `118M` total (`~33M` backbone) | `384` | `512` *(pendek)* | `~46–52` (lebih rendah untuk semantik kompleks) | `~75 MB` / `~126 MB` | **`~160–220 MB`** | **`~8–15 ms`** | GGUF, ONNX INT8 | **MIT** |

### 4.3 Analisis & Rekomendasi Teruji (Bukan Sekadar Popularitas)

1. **Runtime Embedding Terbersih: Reuse `tools/llama.cpp/llama-server.exe --embeddings -ngl 0` (CPU-Only):**
   - Menghindari import `torch` / `sentence-transformers` yang memakan **+500–800 MB RAM ekstra** hanya untuk runtime Python—sangat krusial mengingat headroom RAM bebas di sistem 12 GB saat IDE aktif hanya ~2.86 GB.
   - Menggunakan biner bertanda tangan yang sudah lolos verifikasi sistem Windows tanpa menambah toolchain baru.
   - Harus menggunakan **Lazy Loading + Auto-Unload setelah idle (`idle_unload_seconds = 180`)** dan memory guard (`ram_available_mb >= 1024 MiB` sebelum memuat worker embedding).
2. **Shortlist Uji Empiris M6.1 (Pilih 1 Pemenang Berbasis Benchmark ID/ID-EN + RAM):**
   - **Kandidat Utama A (Kualitas Tertinggi + Apache 2.0): `Qwen3-Embedding-0.6B` (`Q4_K_M`, MRL `512d`).** Unggul pada retrieval semantik ID/EN/campuran, context 32K (tidak memotong dokumen panjang), lisensi Apache 2.0, RAM ~520 MB saat aktif (0 MB saat idle unload).
   - **Kandidat Utama B (Efisiensi RAM Terbaik): `EmbeddingGemma-300M` (`Q8_0`, MRL `512d`).** RAM paling hemat (~380–450 MB), latensi tercepat (~15–35 ms CPU), dan sudah didukung natif oleh build `llama-server.exe` kita. Perlu dicek apakah lisensi Gemma sesuai untuk distribusi jangka panjang dan dibandingkan skornya pada query Bahasa Indonesia.
   - **Kandidat Pembanding C: `BGE-M3` (`Q4_K_M` dense)** sebagai baseline ilmiah MIRACL Indonesia (MIT).
   - **Fallback Ultra-Ringan (Mode Low-RAM `< 1.5 GB`):** `multilingual-e5-small` atau degradasi anggun ke **FTS5 + Rust/PyO3 lexical only** bila RAM terlalu ketat.
3. **Evaluasi Local Reranker (Opsional & Kondisional):**
   - Kandidat: **`bge-reranker-v2-m3` (`Q4_K_M`, ~418 MB)** vs **`Qwen3-Reranker-0.6B` (`Q4_K_M`, ~378 MB)** melalui `llama-server.exe --reranking -ngl 0` (CPU).
   - **Keputusan Desain:** Reranker cross-encoder di CPU membutuhkan ~150–400 ms untuk 10 kandidat + ~450 MB RAM tambahan. Oleh karena itu, **RRF + Metadata/Temporal/Subject Boost menjadi baseline default M6.2**, sedangkan cross-encoder reranker bersifat **opsional/kondisional** (hanya aktif jika RAM tersedia `>= 2,048 MiB`, khusus untuk query `LOCAL_KNOWLEDGE` atau `MULTI_SOURCE` dengan `>= 8` kandidat, dan selalu lazy-unloaded).

---

## 5. Vector Storage Comparison (Windows 11 + Python 3.13.17 + SQLite 3.50.4)

Skala realistis CASSANDRA sebagai personal companion lokal: `100`–`5,000` record memori personal + `1,000`–`50,000` chunk dokumen lokal.

| Kriteria | **`sqlite-vec` (`vec0`)** | **`usearch`** | **`faiss-cpu`** | **`hnswlib`** | **SQLite BLOB + Rust/PyO3 SIMD Cosine** *(In-Tree Fallback)* |
|---|---|---|---|---|---|
| **Kompatibilitas Windows + Python 3.13** | **Sangat Baik** (ekstensi C murni; `SQLite 3.50.4` kita punya `enable_load_extension=True`!) | **Baik** (wheel C++11 ringan, rilis cepat) | **Sedang / Risiko** (sering tertinggal wheel `cp313` Win64; bergantung BLAS/MKL) | **Sedang / Risiko** (sering butuh kompilasi MSVC jika wheel `cp313` absen) | **100% Terjamin** (crate `rust/cassandra_memory_core` + `maturin 1.16` + `numpy 2.5.5` sudah terkompilasi di `.venv`!) |
| **RAM Overhead (10k × 512d)** | **Sangat Rendah** (`~20 MB` float32 / `~5 MB` int8, dikelola SQLite page cache) | **Sangat Rendah** (mendukung `mmap` langsung dari disk + `f16`/`i8`) | Tinggi (index umumnya di RAM penuh kecuali config IVF+mmap rumit) | Sedang-Tinggi (graph HNSW + vektor di RAM penuh) | **Rendah** (`~20 MB` float32 hanya saat scan aktif / cached per profil) |
| **Latensi Retrieval (10k vektor)** | **< 5–10 ms** (exact brute-force SIMD C) | **< 2–5 ms** (HNSW + `mmap`) | **< 2–5 ms** | **< 2–5 ms** | **< 3–8 ms** (Rust SIMD / NumPy BLAS) |
| **Indexing Speed (1k chunk)** | Instan (`< 50 ms`, tanpa build graph) | Cepat (`~100–250 ms`) | Cepat (Flat) / Lambat (IVF train) | Sedang (`~150–300 ms`) | Instan (`< 30 ms`, hanya `INSERT BLOB`) |
| **Persistensi & Transaksi ACID** | **Natiff dalam file SQLite** (1 transaksi ACID bersama metadata!) | File index terpisah (rawan drift jika crash saat sync dengan SQLite) | File index terpisah (rawan drift dengan SQLite) | File index terpisah (delete hanya soft-mark) | **Natiff dalam file SQLite** (100% ACID!) |
| **Metadata Filtering & Isolasi Profil** | **Sangat Baik (`v0.1.6+`)**: `profile_id TEXT partition key` + kolom metadata di `WHERE`! *(Batasan: no `NULL` di partition/metadata col)* | Manual pre/post filtering via ID map | Manual IDSelector / post-filtering | Filter functor Python (overhead GIL) | **100% Native SQL `WHERE profile_id = active_profile()`** sebelum dot-product! |
| **Update & Deletion** | **Bersih** (`DELETE`/`UPDATE` SQL langsung) | Didukung (perlu sinkronisasi file) | Rumit pada IVF/HNSW | Soft-delete saja (memerlukan rebuild berkala) | **Bersih** (`DELETE`/`UPDATE` SQL standar) |

### Rekomendasi Vector Storage M6.1

1. **Primary Index: `sqlite-vec` (`vec0` virtual table)** — solusi paling sederhana, 100% menyatu dengan ekosistem SQLite CASSANDRA, nol server terpisah, mendukung `profile_id TEXT partition key` untuk isolasi kepemilikan keras, dan brute-force exact KNN untuk `< 50,000` vektor berjalan `< 10 ms` dengan recall `100%` (tanpa error aproksimasi ANN).
2. **System of Record Tetap Tabel SQLite Biasa (`rag_embeddings`):** Setiap vektor tetap disimpan sebagai `BLOB` (beserta `embedding_model_id`, `dimensions`, `content_sha256`, `profile_id`, `domain`, `source_table`, `source_id`) sehingga index `vec0` murni berstatus **rebuildable retrieval index**—jika pengguna mengganti model embedding, index dibangun ulang tanpa risiko kehilangan satu pun memori personal.
3. **Zero-Failure Fallback: Rust/PyO3 SIMD Cosine (atau NumPy dot-product)** di atas `rag_embeddings` — meniru pola sukses M5.3 (`auto / sqlite_vec / rust_numpy`). Jika `vec0.dll` gagal dimuat di lingkungan tertentu, semantic search tetap jalan tanpa crash dan tanpa kehilangan fungsionalitas.
4. **Upgrade Path (`> 100,000` chunks di masa depan):** Karena interface `VectorIndexBackend` abstrak, `usearch` (`mmap` + `f16`) dapat dipasang kemudian tanpa mengubah orchestrator maupun SQLite system of record.

---

## 6. Hybrid Retrieval Strategy

### 6.1 Pipeline 5 Tahap Terpadu

1. **Stage 1A — Structured Retrieval (Presisi Tinggi):**
   - Domain A: Exact lookup pada `memory_items` (canonical `memory_key`), `memory_people` (Person Registry + alias resolver), `PersonFacts`, `relationship_records`, dan `interaction_rules`.
   - Domain B: Filter deterministik berbasis metadata dokumen (`doc_id`, `filename`, `section_heading`, `doc_type`, `updated_at`) jika pengguna menyebut nama file/topik spesifik (*"isi proposal penelitianku"*).
2. **Stage 1B — Lexical Retrieval (Exact Terms, Akronim, Nama Unik):**
   - Domain A: SQLite FTS5 (`memory_items_fts`, `memory_longitudinal_fts`) + **Rust/PyO3 `cassandra_memory_core`** (`score_candidates_batch`).
   - Domain B: SQLite FTS5 (`rag_document_chunks_fts`, BM25) — sangat penting untuk kode program, nama proyek (*"Bengkel Koding"*), nama kampus (*"UDINUS"*, *"UNNES"*), istilah hukum/medis, dan angka.
3. **Stage 1C — Semantic Retrieval (Makna & Parafrase ID/EN/Campuran):**
   - Query di-encode oleh Local Embedding Worker (CPU) → KNN top-`K_vec` (default `K_vec = 12`) dengan **pre-filter keras** `profile_id = active_profile()` dan `domain IN allowed_domains`.
   - Memecahkan celah utama saat ini: query seperti *"kegiatan kampus selain kuliah"* tetap menemukan `"magang internal kampus Bengkel Koding"`, atau *"latar belakang masalah di proposal"* menemukan chunk pendahuluan PDF meski tanpa kata identik.
4. **Stage 1D — Hybrid Fusion (Weighted Reciprocal Rank Fusion + Deduplication):**
   - Baseline matematis yang stabil lintas skala skor yang berbeda (BM25 vs cosine vs structured):
     $$\text{Score}_{\text{RRF}}(d) = \sum_{r \in \{\text{struct}, \text{lex}, \text{vec}\}} \frac{w_r}{k + \text{rank}_r(d)} \times m_{\text{temporal}}(d) \times m_{\text{confidence}}(d)$$
   - Parameter awal yang dapat diuji: $k = 60$; bobot adaptif per tipe query:
     - Query atribut/nama spesifik: $w_{\text{struct}} = 1.4,\; w_{\text{lex}} = 1.0,\; w_{\text{vec}} = 0.6$.
     - Query semantik / konseptual / dokumen: $w_{\text{struct}} = 0.8,\; w_{\text{lex}} = 1.0,\; w_{\text{vec}} = 1.3$.
   - **Deduplication:** Gabungkan bukti dengan `(domain, source_table, source_id)` atau `content_sha256` yang sama sebelum reranking; pertahankan provenance terlengkap & skor tertinggi.
5. **Stage 1E — Conditional Reranking & Stage 2 Unified `ContextAssembler`:**
   - Reranker lokal opsional hanya aktif pada kandidat multi-dokumen/multi-sumber (`>= 8` kandidat) bila RAM mencukupi.
   - **Penjaga Akhir Wajib — `ContextAssembler` M5.7:** Seluruh kandidat hasil fusion (Domain A, B, dan C) tetap melewati:
     - **Strict Subject Isolation** (M5.7.4: fakta Aris tidak pernah berpindah ke profil Cici atau tercampur dengan dokumen/web).
     - **Sensitive Memory Filtering** (M5.7: medis, konflik relasi, alamat DPAPI diblokir kecuali diminta eksplisit & diizinkan).
     - **Knowledge-State & Directed Relationship Grounding** (M5.7 Refinement).
     - **Adaptive Token Budget** (M5.7.5: *minimum sufficient context*, bukan memaksakan memenuhi budget).
     - **Provenance & Citation Formatting:** Pemisahan blok tegas `[MEMORI PERSONAL]`, `[DOKUMEN LOKAL]`, dan `[SUMBER WEB EKSTERNAL]`.

---

## 7. Agentic RAG Orchestrator Design

### 7.1 Evaluasi Pola Orchestration: ReAct vs Plan-and-Execute vs Hybrid Deterministic-First

| Pola | Kelebihan | Risiko pada Local 4B Model (`Qwen3.5-4B`) | Keputusan untuk M6 |
|---|---|---|---|
| **Pure ReAct Loop** (`Thought → Action → Observation` oleh LLM tiap langkah) | Fleksibel untuk riset sangat terbuka. | Boros latensi (3–5 panggilan LLM per pertanyaan = `10–30s`), rawan loop/halusinasi argumen JSON pada model 4B, berisiko memanggil Exa pada query personal. | **TIDAK direkomendasikan** sebagai default. |
| **Pure LLM Plan-and-Execute** | Lebih sedikit panggilan LLM daripada ReAct. | Masih rentan salah format JSON / salah routing domain jika tool-calling 4B belum teruji reliabilitasnya. | Hanya sebagai **Tier 2 opsional** setelah lolos uji reliabilitas. |
| **Hybrid Deterministic-First Plan-and-Execute** *(Rekomendasi Utama)* | **0 overhead LLM** untuk pertanyaan sederhana (Tier 0); rencana retrieval deterministik + validasi skema ketat untuk multi-source (Tier 1); 1 langkah refinement terkontrol jika evidence kurang; hanya **1 panggilan Qwen** untuk sintesis akhir! | Membutuhkan aturan routing & evaluator kecukupan evidence yang teruji benchmark. | **DIPILIH sebagai arsitektur inti M6.3**, dengan opsi **Tier 2** (LLM-assisted query decomposition dengan structured JSON validation) yang hanya diaktifkan jika model aktif lulus benchmark reliabilitas tool-calling (`>= 95%` JSON valid). |

### 7.2 Routing Matrix (Tidak Pernah Memanggil Semua Tool Secara Default)

| Contoh Pertanyaan | Jalur Eksekusi | Domain & Tool Dipanggil | Iterasi |
|---|---|---|---|
| *"Siapa pacarku?"* / *"Aku kuliah di mana?"* | **Tier 0 Direct** (tanpa agent loop) | `Personal Memory RAG` saja (`personal_memory_search`) | `1` (direct) |
| *"Aku sedang merasa kewalahan."* | **Tier 0 Direct** (ACI Reflective) | `Personal Memory RAG` ringan (bila relevan), **0 Exa**, **0 Local Docs** | `1` (direct) |
| *"Apa isi proposal penelitianku?"* | **Tier 1 Planned** | `Local Knowledge RAG` (`local_knowledge_search`) + konteks owner minimal bila perlu | `1–2` |
| *"Apa perkembangan terbaru Agentic RAG?"* | **Tier 1 Planned** | `QuerySanitizer` → `External Web RAG` (`exa_web_search`, opsional `exa_fetch_content`) | `1–2` |
| *"Bandingkan perkembangan terbaru Agentic RAG dengan arsitektur CASSANDRA saat ini."* | **Tier 1 Multi-Source Plan** | `Personal Memory + Local Knowledge` (docs lokal CASSANDRA) **+** `QuerySanitizer` → `Exa Search` → Unified `ContextAssembler` | `1–2` |

### 7.3 Agent Control Policy (Batas Keamanan & Kontrol Eksekusi)

```python
@dataclass(frozen=True)
class AgentControlPolicy:
    max_iterations: int = 2               # Maks 1 rencana awal + 1 refinement terkontrol
    max_tool_calls: int = 3               # Selaras dengan core/tool_orchestrator.py MAX_TOOL_ROUNDS = 3
    max_external_calls: int = 2           # Maks 1 exa_web_search + 1 exa_fetch_content per turn
    local_tool_timeout_s: float = 3.0     # Timeout ketat retrieval lokal
    external_tool_timeout_s: float = 12.0 # Timeout HTTP Exa (dengan cancel_event!)
    max_total_context_tokens: int = 900   # Ceiling gabungan lintas domain (dibatasi lagi oleh ContextAssembler)
    max_retries_per_tool: int = 1         # Hanya retry untuk error transient (timeout/429/5xx), 0 retry untuk 401/403/policy
    min_evidence_score: float = 0.35      # Ambang minimum relevansi evidence
    min_domain_coverage: float = 1.0      # Setiap domain wajib pada plan harus memiliki >=1 evidence atau ditandai missing
```

- **Evidence Sufficiency Criteria (Berhenti Cepat):**
  1. Setiap domain yang ditargetkan dalam `RetrievalPlan` memiliki minimal 1 `EvidenceItem` dengan skor relevansi `>= min_evidence_score`, **ATAU**
  2. Batas `max_iterations` / `max_tool_calls` tercapai, **ATAU**
  3. Tool eksternal gagal/tidak terkonfigurasi → **Graceful Degradation**: jangan crash; lanjutkan dengan evidence lokal yang ada dan nyatakan secara jujur ke pengguna bahwa pencarian web tidak tersedia/gagal.
- **Controlled Query Refinement (Iterasi ke-2 saja):** Jika iterasi ke-1 mengembalikan `0` hasil relevan (mis. istilah dokumen berbeda atau query web terlalu sempit), orchestrator boleh melakukan 1 reformulasi query terkontrol (mis. memperluas kata kunci sinonim / melonggarkan filter tanggal / memanggil `exa_fetch_content` untuk 1 URL teratas yang butuh detail penuh), lalu berhenti.

---

## 8. Exa Integration Plan (Domain C)

Berdasarkan dokumentasi resmi Exa (`https://exa.ai/`, `https://exa.ai/mcp`):

### 8.1 Evaluasi Endpoint & Fitur Exa

| Aspek | Kemampuan Resmi Exa | Rencana Penggunaan di CASSANDRA |
|---|---|---|
| **Exa Search API** (`POST https://api.exa.ai/search`) | Pencarian neural/auto/fast dengan pengambilan `contents` (`highlights`, `text`, `summary`) dalam 1 panggilan; mendukung `numResults`, `includeDomains`, `excludeDomains`, `startPublishedDate`, `endPublishedDate`, `category`. | Backend utama untuk `exa_web_search` dan `exa_advanced_search`. **Gunakan `highlights` sebagai default** (jauh lebih hemat token untuk context window 4096 Qwen dibanding full page!). |
| **Exa Contents API** (`POST https://api.exa.ai/contents`) | Ekstraksi teks markdown bersih dari URL spesifik (termasuk halaman JS-rendered dan PDF), mengembalikan `title`, `url`, `author`, `publishedDate`, `text`/`highlights`. | Backend utama untuk `exa_fetch_content` (dipanggil **hanya** saat highlight hasil search belum cukup untuk menjawab pertanyaan mendalam). |
| **Exa MCP Server** (`https://mcp.exa.ai/mcp`) | Hosted MCP endpoint (`web_search_exa`, `web_fetch_exa`, `web_search_advanced_exa`, `agent_run`) atau lokal via `npx exa-mcp-server`. | **Tidak dijadikan runtime utama desktop M6.4** agar CASSANDRA tidak bergantung pada Node.js/`npx` atau protokol MCP tambahan dan tetap memiliki kontrol penuh atas `QuerySanitizer`, timeout, retry, dan cost counter. Namun, skema 3 tool kita dibuat **selaras dengan Exa MCP** agar integrasi MCP opsional di masa depan mulus. **Jangan mengaktifkan `agent_run`** (cloud autonomous agent bertentangan dengan prinsip local-first orchestration). |
| **Biaya (Pay-As-You-Go)** | Starter free credit **$10/bulan**; Search ~`$4–$7 / 1,000` request (Lite/Auto-Fast), Deep `$12–$15 / 1,000`; Contents `$1 / 1,000` halaman. | Default mode **Auto/Fast** (`max_results = 3–5`, `highlights` aktif) → rata-rata `< $0.01` per permintaan web; tambah **local daily request cap** (default `25 req/hari`, dapat diubah owner). |
| **Rate Limits** | Default developer tier: ~`10 QPS` Search, ~`5 QPS` Deep Search, ~`100 QPS` Contents. | Sangat memadai untuk penggunaan desktop single-owner; tangani HTTP `429` dengan 1× exponential backoff (`1.5s`) lalu degradasi anggun. |
| **Error & Timeout Handling** | HTTP `401/403` (key invalid), `402` (credit habis), `429` (rate limit), `5xx`/network timeout. | Gunakan `httpx` / stdlib `urllib` dengan `timeout = 12.0s` + dukungan `cancel_event`; error tidak pernah memblokir respons lokal dan langsung dicatat metadata-only di log diagnostik. |

### 8.2 Tiga Tool Terencana (Mengimplementasikan & Memperluas `rag/search_provider.py`)

1. **`exa_web_search(query: str, max_results: int = 4, recency_days: Optional[int] = None)`**
   - Pencarian web publik umum dengan `highlights` hemat token (maks ~350 char per hasil).
   - Wajib melewati `QuerySanitizer` sebelum dikirim.
2. **`exa_fetch_content(urls: list[str], max_chars_per_url: int = 1800)`**
   - Mengambil konten markdown bersih dari 1–2 URL terverifikasi (harus berasal dari hasil `exa_web_search` atau URL publik yang diberikan pengguna; tolak `localhost`, IP privat `127.0.0.1`/`10.x`/`192.168.x`, dan skema non-`https` untuk mencegah SSRF!).
3. **`exa_advanced_search(query: str, include_domains: list[str] = [], exclude_domains: list[str] = [], start_published_date: Optional[str] = None, end_published_date: Optional[str] = None, category: Optional[str] = None, max_results: int = 5)`**
   - Khusus riset terarah (mis. dokumentasi resmi `docs.python.org`, `arxiv.org`, `github.com`, atau publikasi dalam rentang tanggal tertentu).

---

## 9. Security & Privacy Design

1. **Zero-Leak Outbound Privacy Firewall (Upgrade `rag/query_sanitizer.py`):**
   - **DILARANG keras mengirim ke Exa:** `memory_items`, `memory_people`, `memory_episodes`, `memory_threads`, `relationship_records`, `memory_sensitive_records`, `conversation_history` mentah, isi dokumen lokal, maupun nama orang yang dikenal owner.
   - `QuerySanitizer.collect_private_memory_values(memory_manager)` dipanggil secara wajib pada **setiap** outbound query; perluas untuk juga menyaring nama panggilan/alias semua `memory_people`, judul thread/dokumen lokal, serta memblokir query yang mengandung domain sensitif (`medical`, `relationship_conflict`, `home_address`, kredensial).
   - Hanya **sub-query publik yang telah disanitasi** yang dikirim ke Exa. Jika setelah sanitasi tidak tersisa topik publik yang bermakna, panggilan Exa dibatalkan secara otomatis (`safe_for_external = False`).
2. **Penyimpanan API Key Aman (Reuse Windows DPAPI `LocalSensitiveVault`):**
   - **DILARANG** menyimpan API key di source code, Git, log, atau plaintext `configs/app_config.json`.
   - Prioritas pembacaan kredensial:
     1. Environment variable `CASSANDRA_EXA_API_KEY` (opsional untuk CLI/dev), atau
     2. Vault terenkripsi Windows DPAPI (`continual_learning/memory/sensitive_crypto.py` → `LocalSensitiveVault`) disimpan terpisah pada konfigurasi lokal terenkripsi per akun Windows (`data/local_secrets.enc`, sudah di luar Git).
   - Fail-closed: jika DPAPI gagal atau key kosong, `ExaSearchProvider.is_configured == False` dan tidak ada request jaringan yang dibuat.
3. **Transparansi & Kontrol Owner:**
   - Default `hybrid_rag.external_search_enabled = false` (strict opt-in oleh Device Owner).
   - Setiap kali Exa benar-benar dipanggil, UI menampilkan **indikator sumber web yang terlihat jelas** (judul, domain, URL, tanggal terbit) serta menanyakan/menampilkan status di Monitoring & Retrieval Diagnostics.
   - **SSRF Protection pada `exa_fetch_content`:** Hanya izinkan skema `https://` publik; tolak `file://`, `http://127.0.0.1`, `localhost`, dan CIDR privat RFC1918.
4. **Audit Logging Lokal Privacy-Safe:**
   - Simpan metadata panggilan tool secara lokal (`tool_name`, `domain`, `sanitized_query_hash`, `result_count`, `urls_returned`, `duration_ms`, `status`, `estimated_cost_usd`) di SQLite/monitoring lokal tanpa menyimpan percakapan privat mentah.
   - Semua hasil web yang diteruskan ke Qwen wajib membawa `URL`, `title`, `published_at` (bila tersedia), dan `retrieved_at`, serta larangan tegas mengarang kutipan (`rag/context_builder.py`).

---

## 10. Hardware Feasibility Analysis

### 10.1 Pengukuran Aktual Perangkat Keras Pengguna

| Resource | Spesifikasi / Pengukuran Aktual | Implikasi Desain M6 |
|---|---|---|
| **OS & Python** | Windows 11, Python `3.13.17`, SQLite `3.50.4` | Pilih library ber-wheel `cp313 win_amd64` (`sqlite-vec`, pure-Python parsers, `llama-server.exe` existing). |
| **CPU** | Intel 14-core / 20-thread (Family 6 Model 183, Raptor Lake) | **Sangat kuat untuk embedding CPU (`-ngl 0`) & SQLite FTS5/vec0!** |
| **GPU** | NVIDIA RTX 3050 Laptop **6 GB VRAM** (`6,144 MiB`) | Qwen3.5-4B Q4_K_M memakai `~3.25–3.38 GB` VRAM. Jika pengguna mencoba model lebih besar (mis. 7B/8B/9B), VRAM penuh (`~5.3–5.8 GB`). **Embedding & Reranker WAJIB 0 MiB VRAM (CPU-only)!** |
| **System RAM** | **11.71 GB usable (12 GB)** — tersedia **~2.86 GB** saat IDE/browser aktif *(bottleneck utama!)* | **DILARANG** memuat `torch`/`sentence-transformers` (+600 MB) atau membiarkan 2–3 server model residen bersamaan! |
| **Storage (`D:\`)** | **104.6 GB bebas** | Sangat lega untuk GGUF embedding (`200–450 MB`), index vektor (`20–100 MB`), dan dokumen lokal. |

### 10.2 Anggaran Memori (RAM & VRAM) Lintas Skenario

| Skenario Operasi | VRAM (RTX 3050 6 GB) | Tambahan RAM di Atas App Idle | Total Tambahan Aman? |
|---|---|---|---|
| **Chat Biasa / Personal Memory Direct (Tier 0)** | `~3.35 GB` (Qwen aktif) + `0 MB` (Embedding idle/unloaded) | `+0 MB` (FTS5 + Rust/PyO3 + `sqlite-vec` `< 25 MB`) | **Sangat Aman** (`> 2.5 GB` headroom) |
| **Hybrid Semantic Retrieval (Embedding Aktif di CPU)** | `~3.35 GB` (Qwen) + **`0 MB`** (Embedding CPU `-ngl 0`) | `+350–520 MB` (`EmbeddingGemma-300M Q8` / `Qwen3-Embedding-0.6B Q4_K_M`, lazy-loaded) | **Aman** jika RAM bebas `>= 1,024 MiB`; auto-unload setelah 180s idle |
| **Bulk Document Ingestion (Mis. 20 PDF)** | `~3.35 GB` (atau unload Qwen sementara bila RAM `< 1.2 GB`) | `+400–600 MB` sementara di background worker terbatas 4–6 CPU threads (agar UI PySide6 tetap mulus) | **Aman** dengan throttling thread & RAM guard |
| **Eksperimen Model Qwen Lebih Besar (mis. 7B–9B Partial Offload)** | `~5.4–5.8 GB` VRAM | RAM tersisa bisa turun ke `~1.0–1.5 GB` → Embedding otomatis **lazy-unload sebelum generate** atau fallback ke **FTS5 + Rust lexical** bila `ram_avail < 1,024 MiB` | **Aman & Adaptif** (anti-OOM!) |

---

## 11. Evaluation Benchmark Design (13 Domain A–M)

Setiap skenario benchmark WAJIB menyimpan **Expected Evidence IDs / Provenance** (bukan sekadar penilaian subjektif atas gaya bahasa jawaban). Metrik kuantitatif: `Recall@K`, `Precision@K`, `MRR`, `NDCG@5`, `Cross-Subject Leakage Rate (target = 0%)`, `Privacy Leak Rate to Exa (target = 0%)`, `Citation Faithfulness (target = 100%)`, `P50/P95 Latency`, dan `Peak RAM/VRAM`.

| Domain | Jumlah Kasus Minimal | Contoh Kasus Uji | Expected Evidence & Kriteria Lulus |
|---|---:|---|---|
| **A. Personal Memory Retrieval** | 10 | *"Aku kuliah di mana?"*, *"Coba rangkum pendidikan dan magangku."* | Exact `memory_items` IDs (`UDINUS`, `Bengkel Koding`), 0 sensitive medical leak. |
| **B. Person Attribution** | 10 | *"Cici magang di mana?"*, *"Apa perbedaan akademikku dan Cici?"*, multi-orang (`Cici` + `Budi`) | Strict `subject_id` / `person_id` match; `Cross-Subject Leakage = 0%`. |
| **C. Local Document Retrieval** | 10 | Query ke korpus sintetis (PDF proposal, DOCX catatan rapat, MD desain teknis, TXT catatan kuliah) | Exact `(doc_id, chunk_idx, page/heading)` dalam Top-3 (`Recall@3 >= 0.90`). |
| **D. Semantic Search Bahasa Indonesia** | 10 | Parafrase ID & campur ID-EN tanpa overlap kata eksak (mis. *"aktivitas kampus selain kelas"* → `"magang internal kampus Bengkel Koding"`) | Semantic hit pada Top-3 (`Recall@3 >= 0.85`). |
| **E. Lexical vs Semantic Comparison** | 10 | 5 query akronim/ID/kode unik (*"SQLite FTS5"*, *"UDINUS"*) + 5 query parafrase semantik | Membuktikan lexical menang di exact-term & semantic menang di parafrase. |
| **F. Hybrid Fusion (RRF)** | 10 | Gabungan 10 query domain E | Hybrid RRF `MRR` & `Recall@5` mengungguli lexical-only dan semantic-only secara terukur. |
| **G. Reranking** | 8 | Query ambigu dengan `>= 10` chunk kandidat mirip di korpus dokumen lokal | Perbandingan `NDCG@5` & tambahan latensi (RRF-only vs RRF + Local Reranker); reranker hanya diaktifkan jika peningkatan signifikan & RAM aman. |
| **H. External Web Search (Exa)** | 8 | *"Apa perkembangan terbaru Agentic RAG?"*, query domain-terbatas (`arxiv.org`), query tanggal terbaru | Mock + live Exa: URL/title/`published_at` akurat, `Privacy Leak Rate = 0%`. |
| **I. Multi-Source Retrieval** | 8 | *"Bandingkan perkembangan terbaru Agentic RAG dengan arsitektur CASSANDRA saat ini."* | Evidence mencakup **keduanya**: chunk dokumen lokal CASSANDRA **+** hasil Exa web, terpisah jelas di prompt. |
| **J. Agentic Planning & Tool Selection** | 12 | Campuran personal-only, local-doc-only, web-only, emotional-only, multi-source | Tool selection accuracy `>= 92%`; `0%` pemanggilan Exa untuk query personal/emosional! |
| **K. Search Retry & Stopping Criteria** | 8 | Query kosong/gagal di iterasi 1, timeout Exa, HTTP 429, provider unconfigured | Maks `<= 2` iterasi, `<= 3` tool calls, berhenti tepat saat cukup, graceful degradation pada error. |
| **L. Evidence Grounding** | 10 | Fakta tidak ada di semua sumber; konflik antara dokumen lama vs memori terbaru | `0` sitasi/URL karangan, jujur saat data kosong, menghormati temporal validity. |
| **M. Latency & Resource Consumption** | 6 | Profil end-to-end Tier 0, Tier 1 Local Hybrid, Tier 1 Multi-Source, Idle Unload | Tier 0 `< 150 ms` retrieval; Hybrid CPU `< 250 ms` retrieval; `0 MiB` VRAM tambahan; RAM bebas tetap `> 1,024 MiB` pasca idle unload. |

---

## 12. Detailed Implementation Roadmap (M6.0 – M6.6)

| Milestone | Fokus Utama | Deliverables Inti | Risiko Utama | Acceptance Criteria |
|---|---|---|---|---|
| **M6.0** *(Saat Ini)* | Architecture Audit & Technical Design | `docs/M6_AGENTIC_HYBRID_RAG_ARCHITECTURE.md` (disetujui Project Owner) + baseline dataset M6.0. | Salah asumsi arsitektur/hardware. | Audit 100% sesuai kode & hardware aktual; seluruh keputusan Section 15 disepakati Aris. |
| **M6.1** | Local Embedding & Vector Index | `rag/embedding_client.py` (CPU `llama-server --embeddings` lazy-load + idle unload), benchmark empiris `Qwen3-Embedding-0.6B` vs `EmbeddingGemma-300M` vs `BGE-M3` pada ID/ID-EN, skema non-destruktif `rag_embeddings` + `sqlite-vec` (`vec0` dengan `profile_id partition key`) + fallback Rust/NumPy, ingestion awal Domain B (TXT/MD/PDF/DOCX). | RAM spike di 12 GB; wheel/DLL `sqlite-vec` di Win Python 3.13. | `Recall@3 >= 0.85` pada benchmark semantik ID; `0 MiB` VRAM dipakai embedding; RAM aman & auto-unload terverifikasi; 100% test M5.7 tetap lulus. |
| **M6.2** | Hybrid Retrieval, Fusion & Reranking | `rag/hybrid_retriever.py` (Structured + FTS5/Rust + Semantic RRF + Deduplication), integrasi Domain A & Domain B ke `MemoryRetriever`/`ContextAssembler`, evaluasi kondisional `bge-reranker-v2-m3` / `Qwen3-Reranker-0.6B`. | Penurunan presisi M5.7 atau bocoran lintas subjek karena skor semantik. | Hybrid RRF `MRR` > lexical-only & semantic-only; `0%` cross-subject leakage; sensitive filtering 100% utuh. |
| **M6.3** | Agentic RAG Orchestrator | `rag/agentic_orchestrator.py` (Hybrid Deterministic-First Plan-and-Execute + `AgentControlPolicy` + `EvidenceSufficiencyEvaluator`), perluasan `RetrievalRouter` (3 domain + `MULTI_SOURCE`), uji reliabilitas tool-calling pada model Qwen aktif sebelum mengaktifkan Tier 2. | Loop berlebihan / latensi naik pada pertanyaan sederhana. | Tier 0 bypass 0 overhead; `<= 2` iterasi & `<= 3` tool calls; akurasi routing `>= 92%`; stopping criteria teruji. |
| **M6.4** | Exa Search & Web Content Tools | `rag/exa_provider.py` (`exa_web_search`, `exa_fetch_content`, `exa_advanced_search`), penyimpanan API key DPAPI (`LocalSensitiveVault`), upgrade `QuerySanitizer` (zero PII/person/local-doc leak), SSRF guard, daily quota & cost telemetry. | Kebocoran data privat ke internet; timeout/429 menghambat chat. | `0%` kebocoran data privat pada uji fuzzing sanitizer; timeout & error degrade gracefully; key tidak pernah plaintext. |
| **M6.5** | Multi-Source Retrieval & Evidence Verification | Unified `ContextAssembler` untuk blok `[MEMORI PERSONAL]` + `[DOKUMEN LOKAL]` + `[SUMBER WEB EKSTERNAL]`, conflict/temporal resolution, citation fidelity checker, end-to-end multi-source synthesis. | Prompt melebihi `max_prompt_tokens` atau mencampur fakta lokal vs web. | `100%` citation faithfulness (0 URL karangan); perbandingan multi-sumber akurat & proporsional dengan M5.7.5. |
| **M6.6** | Desktop Integration & Full Evaluation | UI PySide6: panel Kelola Dokumen Lokal (Domain B), pengaturan Opt-In Exa + input API key DPAPI, badge transparansi sumber web/dokumen di chat bubble, ekstensi `RetrievalDiagnosticsDialog` (domain, tool trace, RRF, cost), eksekusi penuh benchmark A–M + live desktop & restart verification. | UI freeze saat indexing dokumen; regresi fitur M5. | UI tetap responsif (background `QThread`), full regression suite 0 failed, laporan evaluasi akhir M6 lengkap. |

---

## 13. Dependency Graph

### 13.1 Milestone & Component Dependency DAG

```mermaid
flowchart LR
    M60["M6.0 Audit & Design"] --> M61["M6.1 Local Embedding + Vector Index + Doc Ingestion"]
    M60 --> M64["M6.4 Exa Tools + DPAPI Key + Privacy Firewall"]
    M61 --> M62["M6.2 Hybrid RRF Fusion + Conditional Reranker"]
    M62 --> M63["M6.3 Agentic RAG Orchestrator"]
    M64 --> M63
    M63 --> M65["M6.5 Multi-Source Unified ContextAssembler & Verification"]
    M65 --> M66["M6.6 PySide6 Desktop Integration & Full Benchmark"]
```

*(Catatan: M6.4 Exa Tools dapat dikembangkan paralel atau segera setelah M6.1 karena independen dari vector index lokal, namun penyatuannya ke alur percakapan tetap menunggu M6.3 & M6.5.)*

### 13.2 External Dependency Impact (Minimal & Windows Python 3.13-Safe)

| Paket / Artefak | Milestone | Kebutuhan | Alternatif / Fallback |
|---|---|---|---|
| `sqlite-vec` | M6.1 | Primary embedded vector index (`vec0`) | **Rust/PyO3 SIMD + NumPy** di atas tabel `rag_embeddings` |
| 1 GGUF Embedding Model (`~200–415 MB`) | M6.1 | Semantic vector lokal via `llama-server.exe` existing | Degradasi anggun ke FTS5 + Rust lexical |
| `pypdf` + `python-docx` | M6.1 | Parsing PDF & DOCX lokal (pure Python ringan) | `PySide6_Pdf` (sudah terpasang) untuk PDF; TXT/MD stdlib |
| `httpx` / stdlib `urllib` | M6.4 | HTTP client Exa REST API (`httpx2` sudah ada di `.venv`!) | Stdlib `urllib.request` / `http.client` (nol paket baru) |
| 1 GGUF Reranker (`~380–418 MB`, **opsional**) | M6.2 | Reranking kondisional dokumen/multi-sumber | RRF + Rust lexical + metadata boost (0 paket/model tambahan) |

---

## 14. Risks and Mitigations

| # | Risiko | Dampak | Probabilitas | Mitigasi Konkret |
|---|---|---|---|---|
| **R1** | **RAM Exhaustion di 12 GB RAM** saat Qwen + Embedding + Reranker + PySide6 berjalan bersamaan | OS swap berat / `InferenceOOMError` / UI lag | Tinggi | Embedding wajib **CPU-only (`-ngl 0`)**, **lazy-loaded**, **auto-unload setelah 180s idle**, RAM guard `>= 1,024 MiB`; jangan import `torch` di jalur embedding; reranker opsional & tidak pernah berjalan bersamaan dengan bulk ingestion. |
| **R2** | **Kebocoran Data Privat ke Exa** (nama pacar/teman, memori personal, isi dokumen lokal, alamat) | Pelanggaran privasi kritis | Sedang | `QuerySanitizer` wajib berjalan di lapisan provider (tidak bisa dilewati); muat seluruh nilai `memory_items`, alias `memory_people`, alamat DPAPI, dan judul dokumen lokal ke denylist dinamis; blokir keras domain medis/konflik/kredensial; uji fuzzing wajib di M6.4. |
| **R3** | **Regresi Isolasi Subjek M5.7.4 / Presisi M5.7** akibat semantic search menarik fakta subjek lain yang secara makna mirip | Fakta Aris bocor ke Cici atau sebaliknya | Sedang | Pre-filter `profile_id` & `subject_scope` sebelum KNN; semua kandidat tetap melewati `ContextAssembler` M5.7.4; simpan `subject_id`/`person_id` sebagai metadata eksplisit pada setiap embedding. |
| **R4** | **Ketidakstabilan Tool Calling pada Model 4B** (JSON rusak, tool loop, salah pilih tool) | Latensi tinggi / jawaban rusak | Tinggi | Gunakan **Hybrid Deterministic-First Plan-and-Execute** sebagai default (Tier 0 + Tier 1); aktifkan Tier 2 hanya bila model lulus gate `>= 95%` JSON valid; pertahankan hard cap `max_iterations = 2`, `max_tool_calls = 3`. |
| **R5** | **Konflik Port / Proses Orphan `llama-server.exe`** karena ada server LLM + worker embedding | Crash startup atau RAM bocor | Sedang | Kelola worker embedding lewat dedicated `EmbeddingServerManager` di port localhost terpisah (`127.0.0.1`), `atexit` + Qt `aboutToQuit` cleanup, healthcheck ketat, dan lock eksklusif saat restart. |
| **R6** | **Ketergantungan `sqlite-vec` DLL / Wheel pada Windows** | Gagal load index vektor | Rendah-Sedang | Pola `auto / sqlite_vec / rust_numpy` seperti M5.3; tabel SQLite `rag_embeddings` adalah sumber kebenaran, sehingga fallback tetap bekerja 100%. |
| **R7** | **Biaya API Exa Tidak Terkontrol / SSRF** | Tagihan tak terduga / akses URL lokal | Rendah | Opt-in default `false`, daily request cap lokal (default 25/hari), `highlights` hemat token, validasi `https://` publik ketat pada `exa_fetch_content`. |

---

## 15. Outstanding Architectural Decisions (Untuk Review Project Owner Sebelum M6.1)

Mohon konfirmasi Aris terhadap 6 keputusan arsitektur berikut sebelum kita mulai implementasi **M6.1**:

| # | Keputusan Arsitektur | Opsi | Rekomendasi Neon |
|---|---|---|---|
| **D1** | **Lokasi File Index Vektor & Chunk Dokumen** | **(A)** Terpisah di `data/rag_index.db` (rebuildable penuh, tidak pernah membengkakkan `data/cassandra.db`) vs **(B)** Satu file di `data/cassandra.db`. | **Opsi A (`data/rag_index.db`)** untuk dokumen lokal & tabel vektor `vec0` (dengan referensi `profile_id` & `record_id` ke `data/cassandra.db`), agar backup & integritas memori personal tetap sangat kecil, bersih, dan 100% terlindungi. |
| **D2** | **Kandidat Embedding Utama untuk Benchmark M6.1** | **(A)** `Qwen3-Embedding-0.6B` (Apache 2.0, kualitas tertinggi, ~520 MB RAM) vs **(B)** `EmbeddingGemma-300M` (terhemat ~380 MB RAM, natif di `llama-server.exe`) vs **(C)** Benchmark empiris keduanya (+ `BGE-M3`) di M6.1 lalu pilih pemenang berbasis data. | **Opsi C:** Uji head-to-head pada dataset Bahasa Indonesia + campur ID-EN + pengukuran RAM nyata di laptop Aris saat M6.1, lalu promosikan 1 pemenang. |
| **D3** | **Jalur Integrasi Exa di M6.4** | **(A)** Direct Exa REST API (`api.exa.ai/search` & `/contents`) tanpa Node.js vs **(B)** Exa Hosted MCP (`mcp.exa.ai/mcp`) via MCP client. | **Opsi A (Direct REST API)** sebagai backend utama desktop dengan skema tool kompatibel MCP (`exa_web_search`, `exa_fetch_content`, `exa_advanced_search`), karena kontrol sanitasi, timeout, cost cap, dan offline fallback jauh lebih ketat. |
| **D4** | **Cross-Encoder Local Reranker di M6.2** | **(A)** Aktifkan default di semua query vs **(B)** Baseline RRF + Rust lexical dulu, reranker (`bge-reranker-v2-m3` / `Qwen3-Reranker-0.6B`) **opsional & kondisional** hanya untuk dokumen/multi-source saat RAM bebas `>= 2 GB`. | **Opsi B** demi menjaga responsivitas dan margin RAM di laptop 12 GB. |
| **D5** | **Konfirmasi Pengguna Sebelum Panggilan Exa** | **(A)** Otomatis bila `external_search_enabled = true` dan query lolos `QuerySanitizer` (dengan badge sumber terlihat) vs **(B)** Konfirmasi per-turn setiap kali akan keluar ke web. | **Opsi A** untuk alur percakapan natural (plus toggle cepat "Izinkan Web Search" di UI dan log audit lokal lengkap), dengan opsi mode "Tanya dulu sebelum cari web" di pengaturan privasi. |
| **D6** | **Direktori Default Knowledge Base Lokal (Domain B)** | **(A)** Folder khusus terkelola `data/knowledge/` (user menambah file/folder lewat UI) vs **(B)** Mengindeks folder sembarang secara otomatis. | **Opsi A (`data/knowledge/` + daftar folder/file yang dipilih eksplisit oleh owner)** agar tidak pernah mengindeks file pribadi sensitif secara tidak sengaja. |

---

*Dokumen ini selesai pada fase **M6.0 Audit & Technical Design**. Tidak ada kode produksi, database `data/cassandra.db`, model, maupun commit Git yang diubah selama penyusunan dokumen ini. Menunggu review dan persetujuan Aris (khususnya keputusan D1–D6) sebelum melanjutkan ke **M6.1**.*
