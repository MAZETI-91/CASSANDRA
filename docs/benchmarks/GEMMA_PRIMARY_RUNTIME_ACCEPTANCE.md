# CASSANDRA Milestone 1 — Gemma-First Full-VRAM Primary Runtime Acceptance Report

**Tanggal Verifikasi:** 2026-12-15 (UTC)  
**Branch:** `feature/qwen35-runtime`  
**Tag Baseline Sebelum Promosi:** `gemma4-full-vram-d3-verified` (commit `1372705`)  
**Hardware:** Intel 14-core / 20-thread, RAM 12 GB (11,995.9 MiB usable), NVIDIA RTX 3050 Laptop GPU (6,144 MiB dedicated VRAM), Windows 11  
**Runtime Engine:** `llama.cpp` CUDA `1.1.0-dev (build 1, commit 59b716523)`  
**Status:** **ACCEPTED (Automated Runtime Suite + Live End-to-End Full-Stack Verification Passed)**

---

## 1. Ringkasan Eksekutif

`Gemma 4 E4B Q4_K_M — Full VRAM Text` (profil konfigurasi **D3**) telah resmi dipromosikan menjadi **model primary default** CASSANDRA melalui `configs/runtime_profiles.json` (`schema_version: 2`), `core/model_profiles.py`, `core/llama_server_manager.py`, `core/startup_manager.py`, dan `core/inference.py`.

Model berikut tetap dipertahankan secara utuh tanpa perubahan destruktif:
- **Fallback stabil:** `Qwen3.5-4B Q4_K_M` (`qwen35-4b-q4-k-m`)
- **Profil Vision (multimodal on-demand):** `Gemma 4 E4B — Hybrid Vision` (`gemma4-e4b-q4-k-m-vision`, tetap hybrid pada GPU 6 GB)
- **Embedding engine:** `EmbeddingGemma-300M Q8_0` (CPU-only `-ngl 0`, lazy load)
- **Database produksi:** `data/cassandra.db` dan `data/rag_index.db` **100% utuh** (SHA256 bit-for-bit identik dengan baseline sebelum migrasi).

---

## 2. Konfigurasi D3 yang Diterapkan (Exact Proven Profile)

Tidak ada parameter D3 yang diubah atau dialihkan secara diam-diam ke D4. Argumen peluncuran aktual yang diverifikasi dari `LlamaServerManager.status_summary().launch_args`:

| Parameter | Nilai Terverifikasi | Argumen Aktual `llama-server.exe` |
|---|---|---|
| Model ID | `gemma4-e4b-q4-k-m-text-fullvram` | `-a gemma4-e4b-q4-k-m-text-fullvram` |
| GGUF | `models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf` | `-m ...` |
| Context | `4096` | `-c 4096` |
| Batch / Ubatch | `256` / `128` | `-b 256 -ub 128` |
| Parallel slots | `1` | `-np 1` |
| GPU layers | `99` (43/43 layers offloaded) | `-ngl 99` |
| Lazy mode | `off` | `--lazy-mode off` |
| Load mode | `dio` (Direct I/O) | `--load-mode dio` |
| Auto-fit | `off` | `-fit off` |
| Tensor override | `token_embd.weight` & `per_layer_token_embd.weight` -> `CUDA0` | `-ot "token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0"` |
| Vision projector | Disabled (text-only primary) | `--no-mmproj` |
| Chat template & reasoning | Jinja ON, reasoning OFF | `--jinja --reasoning off` |
| Flash Attention & KV reserve | Auto / 512 MiB | `-fa auto -cram 512` |
| Web UI | Disabled | `--no-webui` |

---

## 3. Verifikasi Penempatan Buffer Tensor (Full-VRAM Proof)

Dipantau secara langsung dari log startup `llama-server.exe` (`--log-verbosity 5`) dan diparsing otomatis oleh `LlamaServerManager`:

| Metrik Penempatan Memori | Target Acceptance | Hasil Aktual Terukur | Status |
|---|---|---|---|
| `token_embd.weight` -> `CUDA0` | `CUDA0` | Dikonfirmasi melalui `-ot` dan `CUDA0 = 4,731.51 MiB` (`+360 MiB` + `+1,848 MiB` penuh di VRAM) | **PASS** |
| `per_layer_token_embd.weight` -> `CUDA0` | `CUDA0` | Dikonfirmasi melalui `-ot` dan `CPU_Mapped = 0.0 MiB` | **PASS** |
| `CUDA0 model buffer` | `~4,731.51 MiB` | **`4,731.51 MiB`** (43/43 layers) | **PASS** |
| `CPU_Mapped model buffer` | `0 MiB` | **`0.0 MiB`** | **PASS** |
| `CUDA_Host model buffer` | `0 MiB` | **`0.0 MiB`** | **PASS** |
| `sched_reserve` graph splits | `1` | **`splits = 1`** (`nodes = 1886, input objects = 5, input tensors = 17`) | **PASS** |
| `full_vram_resident` flag | `true` | **`true`** | **PASS** |
| Dedicated VRAM (`nvidia-smi` / WDDM `seg 1`) | `< 5,500 MiB` | **`4,961 MiB`** (`nvidia-smi`) / **`4,964.6 MiB`** (WDDM Dedicated) | **PASS** |
| Windows Shared GPU Memory (WDDM `seg 0 + seg 2`) | Rendah, tidak spill ke RAM | **`86.1 MiB`** (konstan) | **PASS** |
| `llama-server.exe` Working Set (RSS) saat idle | Jauh di bawah mode hybrid (~4,142 MiB) | **`498.2 MiB`** | **PASS** |
| Waktu startup `llama-server.exe` | `< 10 s` | **`3,116.3 ms`** (boot awal) / **`2,870.2 ms`** (reload setelah rollback) | **PASS** |
| Boot berhasil saat RAM bebas terbatas (`3,061.8 MiB`) | Berhasil | **Berhasil** (RAM bebas pasca-load: **`2,641.5 MiB`**) | **PASS** |

> [!NOTE]
> Selama verifikasi `--log-verbosity 5`, ditemukan dan diperbaiki sebuah *pipe lock contention bug* pada `core/llama_server_manager.py`: `_drain_output()` sebelumnya memperebutkan `self._lock` dengan `start()`. Penambahan `self._log_lock` khusus menghilangkan deadlock dan mempercepat startup terukur menjadi `~2.87–3.12 s`.

---

## 4. Hasil Pengujian End-to-End (Live Full-Stack Acceptance)

Pengujian dijalankan langsung melalui `InferenceEngine` + `AgenticRagOrchestrator` + `MemoryRetriever` (Rust/PyO3 backend aktif: `active_backend = "rust"`, `self_check_passed = true`) terhadap profil primary `gemma4-e4b-q4-k-m-text-fullvram`:

| Skenario Pengujian | Hasil Aktual | Latency | Throughput | Status |
|---|---|---:|---:|---|
| **1. Fresh Launch Primary Boot** | Langsung boot ke `GEMMA 4 E4B \| PRIMARY \| FULL-VRAM TEXT \| ONLINE` (`full_vram_resident = true`) | `3,116.3 ms` (server) | — | **PASS** |
| **2. Multi-turn Chat (Bahasa Indonesia, Turn 1)** | Respons natural menyapa Aris sesuai konteks arsitektur baru | `1,814.0 ms` | **`41.91 tok/s`** | **PASS** |
| **3. Multi-turn Chat (Bahasa Indonesia, Turn 2)** | Melanjutkan topik migrasi UI secara kontekstual | `1,322.8 ms` | **`42.03 tok/s`** | **PASS** |
| **4. Personal Memory (Owner Fact)** | *"Aku sekarang kuliah di mana?"* -> *"Kamu kuliah di UDINUS Semarang."* (0 leakage fakta lain) | `621.3 ms` | **`40.76 tok/s`** | **PASS** |
| **5. Personal Memory (Person Isolation)** | *"Cici kuliah di mana dan jurusan apa?"* -> *"Cici kuliah di UNNES dengan program studi Kesehatan Masyarakat."* (0 cross-subject leakage) | `880.4 ms` | **`40.82 tok/s`** | **PASS** |
| **6. Local Hybrid RAG + EmbeddingGemma-300M Coexistence** | Rute `local_knowledge`, kanal `["fts5", "vector"]`, mengekstrak tepat kode `CSN-TAURI-2026`. RAM bebas saat koeksistensi: **`1,790.2 MiB`**, Dedicated VRAM: **`4,993 MiB`**, Shared GPU: **`86.1 MiB`** (0 spill) | `1,927.9 ms` | **`41.85 tok/s`** | **PASS** |
| **7. Live Exa External Search** | `test_connection()` HTTP `200` (`479.7 ms`); query rilis Tauri 2 2026 merute ke `external_web` (`used_external_web = true`, 3 sitasi resmi `v2.tauri.app`: Tauri 2.13, 2.12, 2.10.0) | `3,354.6 ms` | **`41.77 tok/s`** | **PASS** |
| **8. Vision Lifecycle & Low-RAM Safety Rollback** | Saat RAM bebas `3,004.8 MiB` (< ambang provisional `4,500 MiB` untuk Hybrid Vision), preflight menolak Vision secara aman (`ok = false`, pesan & saran pemulihan jelas), dan `InferenceEngine` otomatis memulihkan sesi kembali ke `Gemma 4 E4B Full-VRAM Text` (`reload 2,870.2 ms`, `full_vram_resident = true`, 0 crash) | `639.6 ms` (preflight + unload) | — | **PASS** |
| **9. Clean Shutdown & VRAM/Process Release** | `llama-server.exe` berhenti bersih; VRAM kembali ke **`2.0 MiB / 6,144 MiB`** (`6,001 MiB` free), WDDM Dedicated `5.9 MiB`, Shared `4.1 MiB`, 0 proses yatim | — | — | **PASS** |

---

## 5. Verifikasi Regression Suite & Integritas Data

### Automated Pytest Suite
Dijalankan pada lingkungan `.venv` (Python 3.13.17):
- `tests/test_gemma_primary_runtime.py`
- `tests/test_runtime_gemma_integration.py`
- `tests/test_startup_preloader.py`
- `tests/test_m541_qwen35_4b_production.py`
- `tests/test_qwen35_runtime.py`

**Hasil:** **`38 passed in 13.86s`** (`0 failed`, `0 errors`).

### Integritas Database Produksi (SHA256)
Diverifikasi sebelum dan sesudah seluruh rangkaian Milestone 1:
- `data/cassandra.db`: `146480F51C5429AADAB3B182AE0830FABD3CCEA7B3C705F58E6E26A1B84CC667` (**IDENTIK — TIDAK BERUBAH**)
- `data/rag_index.db`: `72A9013AB01DA8920730D81DC8F4F0438D22D9DEA80BBDA18063E72C00C9EFAB` (**IDENTIK — TIDAK BERUBAH**)

---

## 6. Catatan Keterbatasan & Syarat Transisi

1. **Gemma Hybrid Vision pada GPU 6 GB:** Karena Vision memuat projector multimodal (`mmproj`) bersamaan dengan model 4B dan memakai PLE CPU-mapped, ambang preflight RAM bebas sebesar `4,500 MiB` tetap dipertahankan. Bila RAM bebas Windows sedang di bawah `4,500 MiB` (misalnya ketika IDE berat sedang terbuka bersamaan), Vision akan dicegah secara aman tanpa memicu OOM dan otomatis kembali ke `Gemma 4 E4B Full-VRAM Text`.
2. **Fallback Qwen3.5-4B & UI PySide6:** Tetap tersedia dan tidak dihapus hingga pemilik proyek (Aris) menyelesaikan *Manual Owner UAT* pada aplikasi desktop Tauri dan secara eksplisit menyetujui penghapusan.
