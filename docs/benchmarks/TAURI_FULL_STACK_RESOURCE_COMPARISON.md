# CASSANDRA Milestone 4 — Tauri 2 vs PySide6 & Standalone Launch Resource Comparison

**Tanggal Pengukuran:** 2026-12-15 (UTC)  
**Hardware:** Intel 14-core / 20-thread, RAM 11,995.9 MiB usable, NVIDIA GeForce RTX 3050 6GB Laptop GPU, Windows 11  
**Primary Model:** `Gemma 4 E4B Q4_K_M — Full VRAM Text` (profil D3 terverifikasi)  
**Data Sumber Empiris:** `m4_e2e_results.json` & `pyside6_baseline.json` (pengukuran live di sesi dan perangkat yang sama)

---

## 1. Perbandingan Footprint: PySide6 Fallback vs Tauri 2 Standalone

Kedua aplikasi dijalankan penuh hingga `Gemma 4 E4B Full-VRAM` siap menerima percakapan (`43/43` layer di `CUDA0`, `4,961–4,963 MiB` Dedicated VRAM):

| Komponen / Metrik | PySide6 Fallback (`python -m desktop.main`) | Tauri 2 Standalone (`CASSANDRA.exe`, Explorer) | Selisih / Analisis Jujur |
|---|---:|---:|---|
| **Ukuran Binary Standalone** | Membutuhkan runtime Python + PySide6 (~250+ MiB venv) | **`9.09 MB`** (`CASSANDRA.exe`, frontend tertanam) + Python Core venv | Binary UI sangat ringan & siap distribusi |
| **Waktu Startup ke Full-VRAM Ready** | `11.02 s` (ready log) / `15.59 s` (settled) | **`13.05 s`** (Explorer) / `13.10 s` (Terminal) | Sebanding (~13 s end-to-end termasuk Gemma 4B load) |
| **UI Shell / Native Host (WS / Private)** | Tergabung di `python.exe` (`161.7 MiB` WS / `702.8 MiB` Private) | `CASSANDRA.exe` Rust: **`30.0 MiB` WS / `5.9 MiB` Private** | Host Rust sangat hemat (`5.9 MiB` private) |
| **WebView2 Renderer (6 proses)** | Tidak ada (Qt widgets native) | `348.7 MiB` WS / **`152.3 MiB` Private** | Multi-process Chromium WebView2 menambah WS (shared DLL double-counted), tetapi Private unik hanya `152.3 MiB` |
| **Python Core Backend (WS / Private)** | Tergabung di proses UI di atas | `86.2 MiB` WS / `675.5 MiB` Private | 100% memakai ulang `InferenceEngine`, Memory, RAG, Exa, Rust/PyO3 |
| **`llama-server.exe` (WS / Private)** | `544.0 MiB` WS / `5,808.1 MiB` Private | `500.3 MiB` WS / `5,717.9 MiB` Private | Relatif identik (D3 Full-VRAM) |
| **Total Stack Working Set (WS)** | **`712.8 MiB`** | **`984.1 MiB`** (Explorer) / `961.5 MiB` (Terminal) | Tauri `+249–271 MiB` WS terutama karena shared DLL WebView2 |
| **Total Stack Private Commit (Unik)** | **`6,512.1 MiB`** | **`6,551.3 MiB`** (Explorer) / `6,549.9 MiB` (Terminal) | **Hanya `+38–39 MiB` Private Commit unik** untuk seluruh arsitektur UI modern + IPC terpisah! |
| **Dedicated VRAM (`nvidia-smi`)** | **`4,963 MiB`** | **`4,961 MiB`** | **Identik** |
| **Windows Shared GPU Memory (WDDM)** | `~86 MiB` | **`86.1 MiB`** | **Identik (0 spill ke RAM)** |
| **Perilaku `WM_CLOSE` (Klik Tombol `X`)** | **Minimize ke Tray** (1 proses `llama-server.exe` tetap aktif hingga Quit tray) | **Shutdown Bersih Otomatis** (`0` proses yatim, VRAM kembali ke **`2.0 MiB`**) | Tauri menjamin tidak ada `llama-server.exe` yatim saat jendela ditutup |

### Interpretasi Rekayasa yang Jujur
1. **Jangan membandingkan Working Set secara mentah tanpa melihat Private Commit:** Edge WebView2 menjalankan 6 proses sandboxed yang memetakan DLL Chromium yang sama; penjumlahan `Working Set` tampak `~250 MiB` lebih besar dibanding PySide6, padahal memori unik (`Private Commit`) seluruh stack Tauri 2 + Python Core + `llama-server` hanya **`+38 hingga +39 MiB`** dibanding PySide6 (`6,550 MiB` vs `6,512 MiB`).
2. **PySide6 tetap dipertahankan utuh (`desktop/main.py`):** Tidak dihapus dan masih berjalan sukses sebagai fallback sampai Aris menyelesaikan uji penerimaan manual (*Manual Owner UAT*).

---

## 2. Perbandingan Peluncuran: Antigravity Terminal vs Standalone Windows Shortcut (`explorer.exe`)

| Aspek | Diluncurkan dari Antigravity Terminal | Diluncurkan Standalone via `CASSANDRA.lnk` (`explorer.exe`) |
|---|---|---|
| **`launch_origin` (`runtime_pids.json`)** | `antigravity_terminal` | **`standalone_windows`** |
| **Parent Process Chain** | `python.exe > CASSANDRA.exe > ... > Antigravity IDE.exe` | **`python.exe > CASSANDRA.exe > explorer.exe > svchost.exe > services.exe > wininit.exe`** |
| **Boot Time ke Full-VRAM** | `13,098.2 ms` | **`13,049.8 ms`** |
| **`llama-server.exe` WS / VRAM** | `498.6 MiB` WS / **`4,961 MiB` VRAM** | `500.3 MiB` WS / **`4,961 MiB` VRAM** |
| **Total CASSANDRA Stack WS / Private** | `961.5 MiB` WS / `6,549.9 MiB` Private | `984.1 MiB` WS / `6,551.3 MiB` Private |
| **Antigravity IDE (Saat Terbuka Bersamaan)** | `1,204.2 MiB` WS / `2,089.5 MiB` Private (`20` proses) | `1,047.2 MiB` WS / `1,927.3 MiB` Private (`20` proses) |
| **RAM Sistem Bebas (Dengan Monitor + IDE Aktif)** | `2,851.9 MiB` | `2,967.7 MiB` |
| **Independen Jika Antigravity Ditutup** | Tidak (terikat tree terminal IDE) | **Ya — 100% independen!** |

> [!IMPORTANT]
> **Kesimpulan Jujur Mengenai Parent Process:** Memindahkan peluncuran CASSANDRA dari terminal Antigravity ke Start Menu / Desktop (`explorer.exe`) **TIDAK mengecilkan konsumsi memori model Gemma 4 E4B** (`llama-server.exe` tetap memakai `~499–500 MiB` WS dan `4,961 MiB` Dedicated VRAM). Manfaat riilnya adalah **independensi siklus hidup dan pemisahan atribusi**: ketika Aris menggunakan CASSANDRA sehari-hari dan menutup Antigravity IDE, Windows segera membebaskan **`~1.05–1.20 GiB` Working Set (`~1.93–2.09 GiB` Private Commit)** yang sebelumnya dipakai oleh 20 proses Antigravity IDE, sehingga headroom RAM untuk CASSANDRA + Hybrid RAG / Vision jauh lebih lega!

---

## 3. Verifikasi Fungsional End-to-End Melalui Jalur IPC Tauri 2

Seluruh panggilan diverifikasi melalui `core/local_api_server.py` (loopback `127.0.0.1` + autentikasi `Bearer` 256-bit constant-time + SSE streaming):

| Pengujian | Hasil Aktual | Status |
|---|---|---|
| **Keamanan IPC (Zero Unauthenticated Endpoints)** | Seluruh endpoint tanpa token / token salah ditolak `HTTP 401`; binding non-loopback (`0.0.0.0`) ditolak `ValueError` | **PASS** |
| **Full-VRAM D3 Boot via IPC** | `active_model_id = gemma4-e4b-q4-k-m-text-fullvram`, `CUDA0 = 4,731.51 MiB`, `CPU_Mapped = 0.0 MiB`, `splits = 1`, `full_vram_resident = true` | **PASS** |
| **SSE Chat — Owner Personal Memory** | *"Aku sekarang kuliah di mana?"* -> *"Kamu kuliah di UDINUS Semarang."* (`40.59 tok/s`, `1,007.8 ms`, `personal_only`, 0 kebocoran) | **PASS** |
| **SSE Chat — Person Subject Isolation** | *"Cici kuliah di mana dan ambil jurusan apa?"* -> *"Cici kuliah di UNNES dan mengambil program studi Kesehatan Masyarakat."* (`41.22 tok/s`, `928.9 ms`, 0 kebocoran) | **PASS** |
| **Memory & People API** | `GET /v1/people` -> `1` profil (Cinta/Cici), `GET /v1/memory/items` -> `9` item personal | **PASS** |
| **Exa Connectivity via IPC** | `POST /v1/research/test` -> **`HTTP 200 Connected`** (`851.7 ms`, kunci terenkripsi DPAPI) | **PASS** |
| **Explicit Unload & Shutdown** | `POST /v1/runtime/unload` melepaskan VRAM dari `4,961 MiB` -> **`2.0 MiB`**; `WM_CLOSE` berhenti bersih tanpa proses yatim | **PASS** |
| **Integritas SQLite** | `PRAGMA integrity_check = ok` pada `data/cassandra.db` (`9` memory_items, `1` memory_people, `5` memory_episodes, `2` user_profiles) dan `data/rag_index.db` | **PASS** |
| **Regression Suite (`pytest`)** | 41/41 tes lulus (`test_local_api_server.py`, `test_gemma_primary_runtime.py`, `test_runtime_gemma_integration.py`, `test_startup_preloader.py`, `test_m541_qwen35_4b_production.py`, `test_qwen35_runtime.py`) | **PASS** |

---

## 4. Status Acceptance & Daftar UAT Pemilik (Aris)

| Tahap | Status |
|---|---|
| Milestone 1 — Gemma 4 E4B Full-VRAM D3 Primary Runtime | **COMPLETED & VERIFIED** |
| Milestone 2 — CASSANDRA Tauri 2 Desktop App + Standalone Packaging | **COMPLETED & VERIFIED** |
| Milestone 3 — Standalone CASSANDRA Resource Monitor + Packaging | **COMPLETED & VERIFIED** |
| Milestone 4 — Automated Coexistence, Explorer Launch & Regression Validation | **COMPLETED & VERIFIED** |
| **Manual Owner UAT (Aris menguji langsung shortcut Desktop / Start Menu, UI Dark/Light, Vision, RAG, Exa, dan Resource Monitor secara interaktif)** | **PENDING — Belum ditandai selesai sebelum Aris mengonfirmasi langsung** |

> [!TIP]
> **Aturan Keamanan Migrasi:** Jangan menghapus fallback `desktop/` (PySide6) maupun model cadangan `Qwen3.5-4B` sebelum Aris menyelesaikan pengujian interaktif langsung (*Manual Owner UAT*) dan memberikan persetujuan eksplisit.
