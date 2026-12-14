# CASSANDRA M5.4.1 — Qwen3.5-4B Production Promotion & Qwen3.5-2B Removal Report

**Tanggal:** 2026-12-12  
**Branch:** `feature/qwen35-runtime`  
**Status:** **SELESAI & TERVERIFIKASI DI APLIKASI DESKTOP PY-SIDE6 NYATA**  
**Keputusan Pengguna:** Disetujui secara eksplisit oleh pengguna setelah review evaluasi manusia terbutakan pada fase M5.4.

---

## 1. Ringkasan Promosi Model Produksi

`Qwen3.5-4B Q4_K_M` resmi dipromosikan menjadi **satu-satunya model produksi aktif** CASSANDRA, sementara bobot dan referensi runtime aktif `Qwen3.5-2B Q4_K_M` telah dihapus permanen setelah seluruh verifikasi produksi desktop lulus.

| Field | Nilai Terverifikasi |
| :--- | :--- |
| **Model ID** | `qwen35-4b-q4-k-m` |
| **Display Name** | `Qwen3.5-4B Q4_K_M` |
| **Base Model / Source** | `Qwen/Qwen3.5-4B` (`ggml-org/Qwen3.5-4B-GGUF`) |
| **GGUF Path** | `models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf` |
| **Ukuran File Eksak** | `3,032,091,584` byte (`2,891.63 MiB` / `3.032 GB`) |
| **SHA-256 Terverifikasi** | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` (100% cocok) |
| **Runtime Backend** | `llama.cpp` CUDA lokal (`tools/llama.cpp/llama-server.exe`) |
| **Versi Runtime** | `1.1.0-dev (build 1, commit 59b716523)` (EV-signed, tanpa penggantian binary) |
| **Status Registry** | `stable`, `active_status = 1` (satu-satunya model terdaftar) |
| **Fallback Model** | `null` (tidak ada fallback ke model 2B maupun 0.6B) |
| **Memory Scoring Backend** | Native Rust PyO3 (`rust_backend_mode: "auto"`, aktif: `rust`, Python fallback tetap dipertahankan) |

### Backup Pra-Migrasi (Metadata-Only, Tanpa Isi Percakapan Pribadi)
- `data/backups/app_config_pre_m541_20261212T085937Z.json`
- `data/backups/model_registry_pre_m541_20261212T085937Z.json`

---

## 2. Konfigurasi Runtime Produksi

Konfigurasi aktif di `configs/app_config.json` dan default di `desktop/main.py` / `core/`:

- **Konteks default (`context_length`):** `4096` token
- **GPU Offload (`n_gpu_layers`):** `99` (terverifikasi offload penuh `33/33` layer ke GPU)
- **Binding Jaringan:** `127.0.0.1:12345` (loopback-only, `no_webui: true`, `no_mmproj: true`)
- **Concurrency:** `parallel_slots: 1`, hanya satu proses `llama-server.exe` aktif pada satu waktu
- **Penjaga Memori (TIDAK diturunkan):**
  - `min_free_ram_mb: 512`
  - `min_free_vram_mb: 1600`
- **Reasoning Mode:** `off` (`enable_thinking: false`), `cache_ram_mib: 512`, `flash_attn: "auto"`
- **Memory Backend:** `rust_backend_mode: "auto"` (Rust PyO3 aktif, fallback Python tetap tersedia dan teruji)

---

## 3. Pengukuran Perangkat Keras Aktual (`RTX 3050 6 GB` + `12 GB RAM`)

Diukur langsung pada Windows 11, Python `3.13.17`, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MiB` total VRAM), 12 GB RAM sistem dengan konfigurasi produksi `ctx=4096`, `n_gpu_layers=99`:

| Metrik | Produksi `ctx=4096` (M5.4.1) | Referensi M5.4 `ctx=8192` |
| :--- | :--- | :--- |
| **GPU Layer Offload** | **`33/33`** (penuh ke `CUDA0`) | `33/33` |
| **Alokasi Buffer `llama-server`** | `CUDA0 model = 2,881.17 MiB`, `KV = 128.00 MiB`, `RS = 50.25 MiB`, `CPU_Mapped = 341.02 MiB` | `CUDA0 model = 2,881.17 MiB`, `KV = 256.00 MiB` |
| **Startup Penuh 8 Tahap (Cold Run 1)** | `11,799.0 ms` (warmup `419.3 ms`) | `9,090 ms` (server-only) |
| **Startup Penuh 8 Tahap (Cold Restart)** | `10,010.2 ms` (`prod_restart`) / `10,954.5 ms` (`desktop.main`) / `11,083.7 ms` (post-delete) | — |
| **VRAM Sebelum Muat** | `0.0 MiB` | `0.0 MiB` |
| **VRAM Setelah Muat / Puncak Inferensi** | `3,241.0 MiB` → puncak **`3,243.0 – 3,245.0 MiB`** | `3,375 MiB` |
| **Kecepatan Generasi Aktual** | **`40.37 – 41.40 tokens/s`** | `31.8 – 33.1 tokens/s` |
| **Unload VRAM Release** | `3,241.0 MiB` → **`0.0 MiB`** (bebas penuh) | `0.0 MiB` |
| **Reload dari Kondisi Unloaded** | `7,617.6 ms` → VRAM `3,239.0 MiB` | — |
| **VRAM Setelah Penutupan Akhir** | **`0.0 MiB`** (`6,002 MiB` free dari `6,144 MiB`) | `0.0 MiB` |
| **RAM Tersedia (Sebelum → Saat Muat → Stabil Turn)** | `2,919.7 MiB` → dip sesaat `100.0 MiB` saat mmap load → stabil **`797.5 – 831.5 MiB`** saat inferensi | min `1,428 MiB` |

### Catatan Jujur Keterbatasan RAM (12 GB Host)
- Meskipun puncak VRAM `3,245 MiB` memiliki headroom lega (~`2.8 GiB` sisa di RTX 3050 6 GB), proses `mmap` saat pemuatan awal GGUF `3.03 GB` pada laptop 12 GB RAM sempat menurunkan `ram_available_mb` secara transien ke **`100.02 MiB`** segera sesudah load sebelum Windows mereklamasi working set dan stabil kembali di **`~800–831 MiB`** selama percakapan aktif.
- Oleh karena itu:
  1. Ambang keamanan `min_free_ram_mb: 512` dan `min_free_vram_mb: 1600` **dipertahankan secara ketat** dan tidak boleh diturunkan.
  2. Tetap jalankan **maksimal satu** proses `llama-server` pada satu waktu.
  3. Disarankan tidak menjalankan aplikasi pemakan RAM berat (seperti banyak tab browser atau IDE berat) secara bersamaan dengan sesi 4B.

---

## 4. Hasil Verifikasi Produksi Aplikasi Desktop Nyata (PySide6)

Seluruh verifikasi dijalankan **sebelum** penghapusan bobot 2B (ditambah smoke test pasca-penghapusan untuk memastikan tidak ada ketergantungan tersisa):

| # | Skenario Verifikasi | Proses / DB | Hasil Aktual | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Peluncuran PySide6 + Startup 8 tahap (`prod_run1`) | Produksi `data/cassandra.db` (`memory_extractor=None`, memori personal tidak tersentuh) | `startup_success=True`, `33/33` GPU offload, `11,799 ms`, dynamic greeting `65` karakter | **PASS** |
| 2 | Identitas Status Bar & Footer `ChatPanel` | Produksi | Status: `Siap · Qwen3.5-4B Q4_K_M (qwen35-4b-q4-k-m) aktif (llama.cpp CUDA)`; Footer: `Lokal · Qwen3.5-4B Q4_K_M aktif (llama.cpp)...` | **PASS** |
| 3 | Verifikasi `ModelMonitoringDialog` | Produksi | Active model: `qwen35-4b-q4-k-m`, `llama.cpp`, `ctx=4096`, `SHA-256: 217002fa8008...` + tooltip SHA-256 lengkap, selector tunggal `["qwen35-4b-q4-k-m"]`, riwayat 2B tetap terbaca | **PASS** |
| 4 | Inferensi Bahasa Indonesia & Multi-Turn | Produksi | Turn 1 (`1,291.8 ms`, `40.37 tok/s`), Turn 2 (`2,140.5 ms`, `40.93 tok/s`), respons natural & terukur | **PASS** |
| 5 | Pencatatan Metadata `inference_logs` | Produksi | Tercatat `model_id="qwen35-4b-q4-k-m"` (`+2` baris) sementara `148` log `qwen35-2b-q4-k-m` dan `31` log `base-qwen3-0.6b` utuh | **PASS** |
| 6 | Unload & Reload VRAM Release | Produksi | Unload: `3,241 MiB → 0.0 MiB`; Reload: `7,617.6 ms → 3,239 MiB`; Shutdown: `0.0 MiB` | **PASS** |
| 7 | Full OS Process Restart (`prod_restart`, PID terpisah `23412`) | Produksi `data/cassandra.db` | Startup dingin `10,010.2 ms`, `33/33` offload, Rust PyO3 `active_backend="rust"`, 0 mutasi data personal | **PASS** |
| 8 | Aturan Interaksi Persisten Lintas-Restart (`iso_session_a` PID `3120` → `iso_session_b` PID `14192`) | Terisolasi (`m541_iso_test.db`) | `"hey tayo"` → `"aselole"` (`used_model=False`); setelah restart penuh `"HEy TaYo!"` → `"aselole"` (`used_model=False`) | **PASS** |
| 9 | Person Entity & Alias Resolution | Terisolasi | `"Kirana"` + panggilan `"Kiki"` → 1 record kanonis (`preferred_reference="Kiki"`, `aliases=["Kiki"]`, `relationship_to_user="partner"`), 0 referensi jamak `"mereka"` | **PASS** |
| 10 | Koreksi Conversation State (`"Bukan aku yang marah, tapi dia."`) | Terisolasi | `USER.current_emotional_state` dinegasi; `Kiki.current_emotional_state` diafirmasi; respons 4B menerima koreksi tanpa halusinasi | **PASS** |
| 11 | Cross-Session Episodic Memory Recall (riwayat chat kosong) | Terisolasi (`iso_session_b`) | Prompt `"Aku mau lanjut cerita kemarin tentang Kiki."` → 4B menjawab: *"Oke, aku siap mendengarnya. Jadi apa yang terjadi setelah kamu bilang tadi bahwa Kiki lagi sakit dan kamu sibuk magang?"* | **PASS** |
| 12 | CLI Entry Point `python -m desktop.main --smoke-prompt` (sebelum & sesudah hapus 2B) | Terisolasi | Pre-delete: `10.95 dtk`, `41.26 tok/s`, exit `0`; Post-delete (folder 2B sudah dihapus): `11.08 dtk`, `41.40 tok/s`, exit `0` | **PASS** |

---

## 5. Penghapusan Permanen Aset `Qwen3.5-2B` & Audit Cache

Dilakukan **hanya setelah** seluruh verifikasi desktop 4B pada Bagian 4 lulus 100%:

### File & Direktori yang Dihapus
1. `models/gguf/qwen35-2b/Qwen3.5-2B-Q4_K_M.gguf`  
   - SHA-256 terverifikasi sebelum hapus: `9a3d0aa6c920f096441139b6a254542da855223fdad06855ea00c6c087fd713d`  
   - Ruang disk yang dibebaskan: **`1,312,164,352` byte (`1,251.38 MiB` / `1.222 GiB` / `1.312 GB`)**
2. Direktori kosong `models/gguf/qwen35-2b/` (`Test-Path == False`)

### Audit Cache Lainnya
- `models/`: hanya menyisakan `models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf` (`3,032,091,584` byte) beserta `.gitkeep` pada `models/adapters/` dan `models/base/`.
- `D:\Experiment Area\cache\huggingface`: diaudit — tidak terdapat blob/repo khusus `Qwen3.5-2B` (hanya folder hub kosong & `.huggingface-shared-blobs` yang tidak disentuh).
- `data/` & `tools/`: tidak ada cache bobot 2B; runtime `tools/llama.cpp/llama-server.exe` dipertahankan utuh.

---

## 6. Referensi Runtime & UI Lama yang Dibersihkan

Seluruh referensi runtime aktif ke `qwen35-2b-q4-k-m` / `Qwen3.5-2B` telah diganti ke `qwen35-4b-q4-k-m` / `Qwen3.5-4B` (terverifikasi 0 sisa referensi stale via pemindaian `configs/`, `core/`, `desktop/`, `continual_learning/memory/`, `scripts/verify_qwen35_live.py`):

- `configs/app_config.json` — model utama, konfigurasi `llama_cpp`, `expected_sha256`, `model_registry` (1 entri `stable`), `paths.gguf_dir`.
- `desktop/main.py` — `DEFAULT_CONFIG`, `rust_backend_mode: "auto"`, label status bar startup menampilkan `display_name` + `model_id`.
- `desktop/ui/chat_panel.py` — label status & footer `Qwen3.5-4B Q4_K_M`.
- `desktop/ui/startup_screen.py` — hint startup `Qwen3.5-4B`.
- `desktop/ui/monitoring_dialog.py` — penanda `[PRODUKSI · AKTIF]` untuk model produksi tunggal & tooltip `SHA-256` lengkap.
- `core/llama_server_manager.py`, `core/backends/llama_cpp_backend.py`, `core/model_loader.py`, `core/model_registry.py`, `core/startup_manager.py` — nilai default & pesan error/kompatibilitas adapter diperbarui ke `Qwen3.5-4B`.
- `scripts/verify_qwen35_live.py` — harness smoke test diperbarui untuk model tunggal `qwen35-4b-q4-k-m`.
- `README.md` — dokumentasi model produksi utama diperbarui ke `Qwen3.5-4B Q4_K_M` sembari mempertahankan tautan laporan historis.
- Docstring di `core/adaptive_greeting.py`, `core/conversation_depth.py`, `core/conversation_state.py`, `core/inference.py`, `core/prompt_manager.py`, `continual_learning/memory/memory_extractor.py`, `continual_learning/memory/narrative_context.py`.

---

## 7. Integritas SQLite & Pelestarian Data Personal (`data/cassandra.db`)

- **Path Database Produksi:** `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db`
- **`PRAGMA integrity_check`:** **`ok`**
- **Schema Memory Version:** v7 (semua migrasi utuh)
- **Model Registry Aktif:** tepat 1 baris (`qwen35-4b-q4-k-m`, `stable`, `active_status=1`, `ctx=4096`)
- **Data Personal (100% Utuh, Sebelum == Sesudah):**
  - `feedback_records`: `7`
  - `memory_items`: `3`
  - `memory_people`: `1` (utuh, tidak dimodifikasi)
  - `memory_episodes`: `5`
  - `memory_threads`: `4`
  - `memory_write_events`: `12`
- **Riwayat Historis Tetap Terbaca:**
  - `inference_logs`: `31` (`base-qwen3-0.6b`) + `148` (`qwen35-2b-q4-k-m`) + `2` (`qwen35-4b-q4-k-m`) = `181` total.
  - `model_switch_events`: `3` baris lengkap termasuk catatan promosi M5.4.1 (`qwen35-2b-q4-k-m -> qwen35-4b-q4-k-m`, `switched`).

---

## 8. Hasil Regression Test Suite

Dijalankan melalui `.\.venv\Scripts\python.exe -m pytest -q` pasca-penghapusan bobot 2B:

- **Hasil Total:** **`197 passed in 43.76s`** (`0 failed`, `0 skipped`)
- **Pembaruan & Penambahan Test:**
  - `tests/test_qwen35_runtime.py`: diperbarui untuk memvalidasi `qwen35-4b-q4-k-m` sebagai satu-satunya model stabil di `configs/app_config.json`, `ChatPanel`, dan `ModelRegistry.sync_from_config(prune_unlisted=True)`.
  - `tests/test_m541_qwen35_4b_production.py` (4 test baru mencakup 12 butir verifikasi M5.4.1):
    1. 4B satu-satunya model aktif (`stable`) dan default di seluruh konfigurasi & modul runtime.
    2. Tidak ada konfigurasi runtime yang merujuk bobot 2B; folder 2B terhapus; checksum SHA-256 file 4B aktual cocok 100%; artefak riset historis utuh.
    3. Inisialisasi `LlamaCppBackend` (`ctx=4096, ngl=99, 127.0.0.1`), tampilan `ModelMonitoringDialog` & `ChatPanel`, persistensi lintas-restart registry, dan keterbacaan log historis 2B & 0.6B.
    4. Pelestarian `InteractionRuleEngine`, `PersonEntity` alias resolution, `ConversationStateTracker` corrections, Rust PyO3 aktif (`mode="auto"`), dan fallback Python (`mode="python"`).

---

## 9. Konfirmasi Pelestarian Artefak Riset & Evaluasi Historis

Seluruh artefak penelitian dan evaluasi historis **tetap dipertahankan utuh tanpa diubah**:

- `docs/M5_4_CONVERSATIONAL_BENCHMARK.md`
- `docs/M5_4_LOCAL_MODEL_EVALUATION_REPORT.md`
- `data/evaluations/m54_model_comparison.json`
- `docs/QWEN35_MIGRATION_AND_CLEANUP_REPORT.md`
- `docs/QWEN35_INTEGRATION_REPORT.md`
- `docs/M5_1_ADAPTIVE_CONVERSATION_EVALUATION.md`
- `docs/M5_2_MEMORY_EVALUATION.md`
- `docs/M5_3_2_CROSS_SESSION_EVALUATION.md`
- `data/evaluations/m52_live_eval_results.json`
- `scripts/eval_m54_model_comparison.py`
- `kaggle/` (seluruh arsip notebook eksperimen)
- Log historis `inference_logs` dan `model_switch_events` di `data/cassandra.db`
