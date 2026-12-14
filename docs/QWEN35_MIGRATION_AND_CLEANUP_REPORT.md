# CASSANDRA — Laporan Migrasi Penuh ke Qwen3.5-2B & Pembersihan Model Lama

**Branch:** `feature/qwen35-runtime`  
**Tanggal:** 2026-12-06  
**Target:** Beralih sepenuhnya dari `Qwen/Qwen3-0.6B` (PyTorch/Transformers) ke `Qwen/Qwen3.5-2B` (`Q4_K_M` GGUF via `llama.cpp` CUDA) sebagai **satu-satunya model utama CASSANDRA** (tanpa fallback aktif ke `Qwen3-0.6B`), membersihkan bobot/cache/registrasi/referensi model lama dan adapter M1/M2 yang tidak kompatibel, sambil mempertahankan 100% data personal (`data/cassandra.db`) dan artefak penelitian/eksperimen.

---

## 1. Model Aktif & Identitas SHA-256

| Field | Nilai Terverifikasi |
|---|---|
| `model_id` (Registry) | `qwen35-2b-q4-k-m` |
| `display_name` | `Qwen3.5-2B Q4_K_M` |
| `base_model` | `Qwen/Qwen3.5-2B` |
| `base_model_revision` | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| `runtime_backend` | `llama.cpp` |
| `quantization` | `Q4_K_M` (`file_type = 15`) |
| `model_path` | `models/gguf/qwen35-2b/Qwen3.5-2B-Q4_K_M.gguf` |
| Ukuran File GGUF | `1,312,164,352` bytes (`1,251.38 MiB`) |
| `general.architecture` | `qwen35` |
| `block_count` | `25` |
| `native_context_length` | `262,144` (dibatasi aman pada `4,096` di runtime lokal) |
| `has_chat_template` | `True` (native Jinja chat & tool template) |
| **SHA-256** | `9a3d0aa6c920f096441139b6a254542da855223fdad06855ea00c6c087fd713d` |
| `default_active_model_id` | `qwen35-2b-q4-k-m` |
| `fallback_model_id` | `null` (tidak ada fallback aktif ke `Qwen3-0.6B`) |
| `status` | `stable` (`active_status = 1`, satu-satunya model terdaftar) |

---

## 2. Backend & Versi Runtime Aktual yang Digunakan

| Komponen | Nilai Terverifikasi |
|---|---|
| Backend Aktif | `llama.cpp` (OpenAI-compatible HTTP lokal di `http://127.0.0.1:12345/v1`) |
| Executable | `D:\Experiment Area\Project\CASSANDRA\tools\llama.cpp\llama-server.exe` |
| Versi Runtime (`--version`) | `1.1.0-dev (build 1, commit 59b716523)` (setara upstream `llama.cpp b12973`) |
| Sumber Binary Resmi | Arsip rilis resmi `Ollama v0.40.21` (`ollama-windows-amd64.zip`, SHA-256: `fa72024c5efea1161a595d09838e045f2a100feb8ab0c01f4d5b3c9d92c64130`), diekstrak komponen `lib/ollama/llama-server.exe` + `lib/ollama/cuda_v12/*.dll` (`45` file, `1,266.23 MiB`) |
| Tanda Tangan Digital | **Valid (EV Authenticode)** — `CN=Ollama Inc., O=Ollama Inc., Toronto, CA` (DigiCert timestamp) pada `llama-server.exe`, `ggml-base.dll`, `ggml-cuda.dll`, `cublas64_12.dll` |
| Status Windows Smart App Control | **Tetap Aktif 100%** (`VerifiedAndReputablePolicyState = 1`; tidak pernah dinonaktifkan atau dilewati) |
| Binding & Isolasi Jaringan | Loopback ketat `127.0.0.1:12345` (`--no-webui`, `--no-mmproj`, `--reasoning off`, `--jinja`, `-np 1`, `-c 4096`, `-ngl 99`, `-cram 512`, `-fa auto`) |

---

## 3. Bukti Live Inference & GPU Offload RTX 3050

Hasil langsung dari `tools/llama.cpp/llama-server.exe --list-devices` dan log `llama-server` pada pengujian live:

```text
CUDA0: NVIDIA GeForce RTX 3050 6GB Laptop GPU (6143 MiB, 5154 MiB free)
llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3050 6GB Laptop GPU) (0000:01:00.0) - 5154 MiB free
load_tensors: offloading output layer to GPU
load_tensors: offloading 24 repeating layers to GPU
load_tensors: offloaded 26/26 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   397.85 MiB
load_tensors:        CUDA0 model buffer size =  1204.91 MiB
llama_kv_cache:      CUDA0 KV buffer size    =    48.00 MiB
llama_memory_recurrent: CUDA0 RS buffer size =    19.27 MiB
sched_reserve:      CUDA0 compute buffer size =   56.02 MiB
```

- **GPU Layer Offload:** **`26/26` layer (100%)** dipetakan penuh ke `CUDA0` (NVIDIA GeForce RTX 3050 6GB Laptop GPU).
- **Kecepatan Generasi Aktual:** **`90.99 – 93.07 tok/s`** selama 10-turn live Bahasa Indonesia dan **`92.21 tok/s`** pada live `desktop.main --smoke-prompt`.
- **Waktu Startup Server:** `1,875.5 ms` (~1.88 dtk, warm file cache) hingga `29,508.88 ms` (cold disk read pertama).
- **Live Native Jinja Tool Calling:** `1` round eksekusi tool allowlisted `get_campus_library_status` (`python_handler_invoked_count = 1`, fakta `20:00 WIB` terverifikasi di jawaban akhir, latensi total `1,336.07 ms`).

---

## 4. Hasil Pengujian Multi-Turn, Bahasa Indonesia, Memory Retrieval & Error Recovery

Dijalankan melalui harness live [`scripts/verify_qwen35_live.py`](../scripts/verify_qwen35_live.py) menggunakan komponen PySide6 asli (`ChatPanel` + `ChatSessionController` + `_PythonWorkerThread` + `InferenceEngine` + `LlamaCppBackend` + `MemoryRetriever` + `PersonalFactResolver`) terhadap database SQLite terisolasi (tanpa menyentuh `data/cassandra.db`):

| Aspek Uji | Hasil | Detail Terukur |
|---|---|---|
| Percakapan Bahasa Indonesia 10-Turn Berurutan | **LULUS (10/10)** | `0` kegagalan; respons alami Bahasa Indonesia; `zero_think_tag_leaks = true` |
| Throughput & Latensi (9 turn LLM) | **LULUS** | `90.99 – 93.07 tok/s`, latensi `920.05 – 3,010.49 ms` (`59 – 256` token) |
| Adaptive Greeting | **LULUS** | `adaptive_greeting_ok = true` (menyapa pengguna dengan nama tersimpan) |
| Memory Retrieval (LLM-Grounded) | **LULUS** | Turn 3 & Turn 7 mengambil `2` memori personal (`retrieved_memory_count = 2`); Turn 7 terverifikasi grounded (`llm_memory_grounded = true`) |
| Deterministic Personal Identity Recall | **LULUS (dengan catatan)** | Turn 6 (`"Sebutin siapa namaku dan di mana aku kuliah?"`) dijawab langsung oleh `PersonalFactResolver` (`resolution_source = "personal_memory"`, `16.33 ms`) untuk fakta nama (`profile.name`); pertanyaan majemuk dua fakta sekaligus saat ini memprioritaskan intent `user_name` pertama |
| Simulasi Error Inference & Pemulihan GUI | **LULUS** | Injeksi `BackendTimeoutError` tertangkap bersih di banner error GUI (`simulated_error_caught_cleanly = true`), aplikasi tetap terbuka responsif, dan turn berikutnya langsung pulih normal (`recovered_after_error = true`, panjang balasan `158` karakter) |
| Pembatalan, Unload, Reload & Shutdown | **LULUS** | `cancel_ok = true`, `server_stopped_after_unload = true`, `reloaded_ok = true`, `server_stopped_after_shutdown = true` |
| Audit Privasi Monitoring (`inference_logs`) | **LULUS** | `13` baris log metadata-only, **`zero_raw_content_leak = true`** (nol teks prompt, memori, maupun balasan tersimpan di log) |

---

## 5. Pengukuran Penggunaan RAM & VRAM

Hardware: Windows 11, Python 3.13.17, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6,144 MiB` total VRAM), System RAM `11,995.87 MiB` (~12 GB).

| Fase Pengujian | VRAM Terpakai (MiB) | VRAM Bebas (MiB) | RAM Terpakai (MiB) | RAM Tersedia (MiB) |
|---|---:|---:|---:|---:|
| Baseline (sebelum memuat model) | `2.0` | `6,001.0` | `10,068.71` | `1,927.16` |
| Setelah `llama-server` memuat `Qwen3.5-2B Q4_K_M` | `1,429.0` | `4,574.0` | `11,201.25` | `794.61` |
| Puncak selama 10-turn live GUI (`ctx=4096`) | `1,435.0` | `4,568.0` | `11,201.25` | `794.61` |
| Setelah `unload_active_model()` | `2.0` | `6,001.0` | — | — |
| Setelah `controller.shutdown()` | `2.0` | `6,001.0` | — | — |

VRAM kembali penuh ke baseline (`2.0 MiB`) baik saat unload manual maupun saat aplikasi ditutup, tanpa kebocoran proses `llama-server.exe`.

---

## 6. Daftar File Model Lama, Cache & Arsip Sementara yang Dihapus

Seluruh berkas bobot & cache lokal `Qwen3-0.6B` di drive `D:` telah diaudit kepemilikan `.refs`-nya dan dihapus bersih setelah Qwen3.5-2B lulus pengujian live GPU:

| Path yang Dihapus | Jenis | Jumlah / Ukuran |
|---|---|---:|
| `D:\Experiment Area\cache\huggingface\hub\models--Qwen--Qwen3-0.6B` | Cache repo HF `Qwen/Qwen3-0.6B` (metadata, tokenizer, snapshots, refs) | `22` file (~`4.28 MiB`) |
| `D:\Experiment Area\cache\huggingface\hub\.locks\models--Qwen--Qwen3-0.6B` | Lock directory HF `Qwen3-0.6B` | direktori lock |
| `D:\Experiment Area\cache\huggingface\hub\blobs\6f\6f87d3bff66602a9611e541180dec950a6b6a9068ca274ee43ac8f83550f0223` (+ `.refs`) | Bobot `model.safetensors` `Qwen3-0.6B` (terverifikasi `.refs` -> `models--Qwen--Qwen3-0.6B`) | `1,503,300,328` bytes (`1,433.66 MiB`) |
| `D:\Experiment Area\cache\huggingface\hub\blobs\6a\6aec39639a0a2d1ca966356b8c2b8426a484f80ff80731f44fa8482040713bdf` (+ `.refs`) | Blob `tokenizer.json` `Qwen3-0.6B` (terverifikasi `.refs` -> `models--Qwen--Qwen3-0.6B`) | `11,422,654` bytes (`10.89 MiB`) |
| `D:\Experiment Area\cache\huggingface\xet` | Cache/log unduhan Xet dari unduhan `Qwen3-0.6B` (`2026-11-30`) | `1` file (`0.18 MiB`) |
| `D:\Experiment Area\Project\CASSANDRA\tools\ollama` | Direktori ekstraksi sementara arsip rilis Ollama setelah 45 file EV-signed `llama.cpp` CUDA dipindahkan ke `tools/llama.cpp/` | `75` file (`2,287.60 MiB`) |

**Total ruang disk drive `D:` yang dibebaskan:** ~**`3,736.6 MiB` (~`3.65 GiB`)**.  
*(Direktori proyek `models/base/` dan `models/adapters/` telah diaudit dan tidak menyimpan file bobot lama—hanya berisi `.gitkeep`.)*

### Audit Adapter Lama yang Tidak Kompatibel (M1, M2-A, M2-B)

- Adapter `m1-bootstrap-lora`, `m2a-naive-lora`, dan `m2b-replay-lora` dilatih khusus untuk arsitektur `Qwen/Qwen3-0.6B` dan **tidak kompatibel** dengan `Qwen/Qwen3.5-2B`.
- Ketiganya telah **dihapus dari `configs/app_config.json`, `model_registry` di `data/cassandra.db`, dan UI pemilihan model**.
- Guard kompatibilitas di `core/model_registry.py` (`validate_adapter_compatibility()`) **tetap dipertahankan** sebagai pengaman aktif agar adapter lama `Qwen3-0.6B` tidak pernah dapat dipasang ke `Qwen3.5-2B`.

---

## 7. Daftar Konfigurasi, Registry & Kode Lama yang Dibersihkan

### A. Perubahan Konfigurasi, Kode & Dokumentasi

| File | Pembersihan & Pembaruan yang Dilakukan |
|---|---|
| `configs/app_config.json` | Menjadikan `qwen35-2b-q4-k-m` (`llama.cpp`, `status: "stable"`, `runtime_version`, `model_sha256`) sebagai satu-satunya model terdaftar; `default_active_model_id = "qwen35-2b-q4-k-m"`; `fallback_model_id = null`; menghapus `base-qwen3-0.6b`, `m1-bootstrap-lora`, `m2a-naive-lora`, `m2b-replay-lora`, serta path legacy (`hf_cache_dir`, `base_model_dir`, `adapters_dir`); menaikkan `llama_cpp.log_verbosity` ke `4`. |
| `core/model_registry.py` | Menambahkan `remove_model()` & `prune_unlisted_models()`; memperbarui default `sync_from_config(..., prune_unlisted=False)` ke `qwen35-2b-q4-k-m` / `llama.cpp`; memperbarui `get_fallback_model()` agar mengembalikan `None` saat `fallback_model_id: null`. |
| `core/inference.py` | Mengatur default `InferenceEngine.from_config()` ke `llama.cpp` saat `llama_backend` aktif; menghapus silent fallback ke `transformers`/`Qwen3-0.6B` pada mode single-model `llama.cpp` (`fallback_version=None`); menambahkan petunjuk tool-use ringkas Bahasa Indonesia saat `tool_calling_enabled=True`. |
| `core/llama_server_manager.py` | Menghapus kode sementara mode runner `ollama` yang tidak terpakai (~260 baris); mempertahankan `_default_http_get` langsung via `http.client.HTTPConnection`, `log_verbosity=4`, dan pesan diagnostik WinError 4551. |
| `core/backends/llama_cpp_backend.py` | Menghapus branch `_generate_via_ollama_chat` yang tidak terpakai (~141 baris); mempertahankan `timeout_s=5.0` pada probe VRAM `nvidia-smi`. |
| `core/prompt_manager.py` | Memperbarui docstring dari `Qwen3-0.6B` ke `Qwen3.5-2B` (tanpa mengubah `PROMPT_VERSION` demi kompatibilitas historis). |
| `desktop/main.py` | Memperbarui `DEFAULT_CONFIG` ke `Qwen3.5-2B Q4_K_M` saja (`fallback_model_id: None`, tanpa `hf_cache_dir`); memanggil `model_registry.sync_from_config(config, prune_unlisted=True)` saat startup; menambahkan flag CLI `--db-path` untuk smoke test terisolasi; memperbarui log startup ke `engine.active_model_id` / `engine.active_backend_name` / `engine.is_model_loaded`. |
| `desktop/ui/chat_panel.py` | Mengganti seluruh label footer & status default `Qwen3-0.6B (FP16)` menjadi `Qwen3.5-2B Q4_K_M (llama.cpp)`. |
| `desktop/ui/monitoring_dialog.py` | Menghapus catatan usang `Model eksperimental (M1/M2-A/M2-B)` dan menggantinya dengan pernyataan non-klinis CASSANDRA; menyesuaikan label tombol saat hanya 1 model aktif (`Muat Model Aktif`). |
| `scripts/verify_qwen35_live.py` | Memperbarui harness live agar berjalan terhadap konfigurasi single-model `qwen35-2b-q4-k-m` tanpa ketergantungan pada `base-qwen3-0.6b`, serta memverifikasi UI footer, LLM-grounded memory retrieval, dan tool calling live. |
| `.gitignore` & `README.md` | Membersihkan entri sementara `tools/ollama/` & `models/ollama/` dari `.gitignore`; memperbarui `README.md` agar mencerminkan arsitektur Qwen3.5-2B (`llama.cpp` CUDA) sebagai model utama tunggal. |
| `tests/test_model_monitoring.py` & `tests/test_qwen35_runtime.py` | Memisahkan config sintetis multi-adapter untuk 2 uji unit M4 lama dan menambahkan 3 uji regresi baru (konfigurasi tunggal Qwen3.5 + UI footer, `prune_unlisted` menjaga seluruh data personal/log, serta single-model `llama.cpp` tidak pernah silent fallback ke `transformers`). |

### B. Migrasi Aman `model_registry` pada `data/cassandra.db` (Nol Data Personal Hilang)

Migrasi dijalankan secara atomik hanya pada tabel `model_registry` + 1 entri audit `model_switch_events`. Jumlah baris seluruh tabel personal dan monitoring diverifikasi **sebelum dan sesudah migrasi**:

| Tabel SQLite (`data/cassandra.db`) | Sebelum Migrasi | Sesudah Migrasi | Status |
|---|---:|---:|---|
| `memory_items` (memori pribadi) | `3` | `3` | **100% Terjaga** |
| `memory_history` | `4` | `4` | **100% Terjaga** |
| `memory_settings` (pengaturan personalisasi) | `6` | `6` | **100% Terjaga** |
| `memory_access_logs` | `17` | `17` | **100% Terjaga** |
| `memory_extraction_events` | `18` | `18` | **100% Terjaga** |
| `feedback_records` (experience store & feedback) | `7` | `7` | **100% Terjaga** |
| `inference_logs` (riwayat log inference historis) | `31` | `31` | **100% Terjaga** |
| `conversation_summaries` / `user_preferences` / `dataset_exports` | `0` / `0` / `0` | `0` / `0` / `0` | **100% Terjaga** |
| `model_registry` | `5` (`base-qwen3-0.6b`, `m1`, `m2a`, `m2b`, `qwen35`) | `1` (**hanya `qwen35-2b-q4-k-m`**, `active_status=1`) | **Dibersihtuntaskan** |
| `model_switch_events` | `0` | `1` (`base-qwen3-0.6b` -> `qwen35-2b-q4-k-m`, `switched`) | **Tercatat Audit** |

---

## 8. Daftar Artefak Eksperimen & Penelitian yang Dipertahankan

Seluruh notebook pelatihan/benchmark, dataset evaluasi, hasil eksperimen historis, dan laporan penelitian tetap dipertahankan utuh sebagai arsip eksperimen:

| Path Artefak yang Dipertahankan | Ukuran (bytes) |
|---|---:|
| `kaggle/CASSANDRA_Qwen35_2B_Benchmark_v1.ipynb` | `33,697` |
| `data/evaluations/milestone2_baseline_report.md` | `14,221` |
| `data/evaluations/milestone2_baseline_results.json` | `15,547` |
| `data/evaluations/synthetic_baseline_prompts.json` | `4,674` |
| `docs/M4_MODEL_MONITORING.md` | `9,396` |
| `docs/QWEN35_INTEGRATION_REPORT.md` | `10,635` |
| `data/cassandra.db` (seluruh data personal, feedback, memori, & log historis) | utuh (gitignored) |

---

## 9. Hasil Full Automated Test Suite & Live Desktop Smoke Test

| Pengujian | Perintah | Hasil |
|---|---|---|
| Full Automated Unit & GUI Test Suite | `.\.venv\Scripts\python.exe -m pytest -v` | **`104 passed` dalam `11.77s`** (`0` failed, `0` errors) |
| Live RTX 3050 10-Turn + Memory + Recovery + Tool Harness | `.\.venv\Scripts\python.exe scripts\verify_qwen35_live.py` | **Exit code `0`** (`26/26` GPU layers, `10/10` turns @ `90.99–93.07 tok/s`, `1` live tool round, error recovery OK, VRAM `1,435 -> 2.0 MiB`, `zero_raw_content_leak = true`) |
| Live Desktop App Smoke Test (terisolasi `--db-path`) | `.\.venv\Scripts\python.exe -m desktop.main --no-tray --db-path "%TEMP%\cassandra_desktop_smoke_test.db" --smoke-prompt "Halo CASSANDRA, aku sedikit lelah hari ini."` | **Exit code `0`** (startup `llama-server` `1,875.5 ms`, balasan Bahasa Indonesia `68` token dalam `932.0 ms` @ `92.21 tok/s`, VRAM `1,431.0 MiB`, `safety_post_ok = True`, `llama-server` berhenti bersih) |
| Live Desktop App Launch pada `data/cassandra.db` Asli | `.\.venv\Scripts\python.exe -m desktop.main --no-tray --auto-close-ms 1500` | **Exit code `0`** (`active_model=qwen35-2b-q4-k-m`, `backend=llama.cpp`, `model_loaded=False` lazy startup, `data/cassandra.db` utuh) |
