# CASSANDRA Resource Monitor — Standalone Implementation & Evaluation Report

**Tanggal Evaluasi:** 2026-12-15 (UTC)  
**Aplikasi:** `CASSANDRA Resource Monitor` (`com.cassandra.resourcemonitor`, Tauri 2 + Native Rust Win32/WDDM/NVML)  
**Instalasi Standalone:** `C:\Users\muham\AppData\Local\CASSANDRA Resource Monitor\CASSANDRA Resource Monitor.exe` (`8.27 MB`, LTO + stripped)  
**Shortcut:** Start Menu (`Programs\CASSANDRA\CASSANDRA Resource Monitor.lnk`) & Desktop (`CASSANDRA Resource Monitor.lnk`)  
**Hardware:** Intel 14-core / 20-thread, 11,995.9 MiB usable RAM, NVIDIA GeForce RTX 3050 6GB Laptop GPU, Windows 11

---

## 1. Arsitektur Telemetri Native (Tanpa Polling PowerShell/WMIC)

Backend monitoring dibangun 100% di Rust (`apps/resource-monitor/src-tauri/src/monitor.rs`) menggunakan API kernel Windows dan GPU langsung:

| Domain Metrik | API Aktual yang Digunakan | Validasi Live |
|---|---|---|
| Physical RAM & Commit/Pagefile (terpisah) | `kernel32.dll::GlobalMemoryStatusEx` (`MEMORYSTATUSEX`) | Terverifikasi (`RAM 11,995.9 MiB`, `Commit 27,733.3 MiB`) |
| CPU Sistem | `kernel32.dll::GetSystemTimes` (delta idle/kernel/user) | Terverifikasi (`3.7%–7.9%` idle sistem) |
| Dedicated VRAM & Shared GPU Memory (WDDM) | `dxgi.dll::CreateDXGIFactory1` + `gdi32.dll::D3DKMTQueryStatistics` (Type 3 `SEGMENT`, offset `800`) | **Active (`wddm = true`)** — memisahkan `seg 1` Dedicated vs `seg 0 + seg 2` Shared WDDM secara ketat |
| GPU Compute Util, Temp, & Per-PID VRAM | Dynamic `LoadLibraryW("nvml.dll")` (`nvmlInit_v2`, `nvmlDeviceGetMemoryInfo`, `nvmlDeviceGetUtilizationRates`, `nvmlDeviceGetTemperature`, `nvmlDeviceGetCompute/GraphicsRunningProcesses_v3`) | **Active (`nvml = true`)** — mendeteksi `NVIDIA GeForce RTX 3050 6GB Laptop GPU` |
| Proses & Memori Per-Proses | `CreateToolhelp32Snapshot`, `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`, `K32GetProcessMemoryInfo(PROCESS_MEMORY_COUNTERS_EX)`, `GetProcessTimes`, `QueryFullProcessImageNameW` | Terverifikasi (`Working Set`, `Private Usage`, `Peak WS`, `CPU %`) |
| Atribusi Komponen CASSANDRA (Anti PID-Reuse) | Membaca `data/runtime_pids.json` dan memvalidasi `(pid, exe_path, create_time_unix ±3s)` | Terverifikasi — membedakan UI, Core, `llama-server`, `EmbeddingGemma`, Monitor Self, dan `Antigravity IDE` |

---

## 2. Pengukuran Overhead Mandiri (Self-Footprint)

Diukur pada binary terpasang `CASSANDRA Resource Monitor.exe` yang berjalan standalone pada interval sampling default **`1000 ms`** selama 10 detik setelah stabilisasi WebView2 (dengan JSONL logger aktif):

| Metrik Overhead Monitor | Nilai Rata-Rata (10 sampel) | Nilai Maksimum | Catatan Teknis |
|---|---:|---:|---|
| **Total CPU % (Rust + WebView2)** | **`0.10%`** | **`0.15%`** | Sampling Win32/WDDM/NVML langsung tanpa spawn subprocess; sampel berkisar `0.07%–0.15%` |
| **Rust Binary (`CASSANDRA Resource Monitor.exe`) WS** | **`44.4 MiB`** | `44.4 MiB` | Private Commit binary Rust hanya **`19.0 MiB`** |
| **Edge WebView2 (6 proses helper)** | `333.9 MiB` WS | `339.0 MiB` WS | Private Commit unik seluruh 6 helper WebView2: **`148.7 MiB`** |
| **Total Monitor Tree (Working Set)** | **`379.8 MiB`** | `383.4 MiB` | Mencakup *shared DLL double-counting* antar 6 proses sandbox WebView2 |
| **Total Monitor Tree (Private Commit Unik)** | **`169.5 MiB`** | `169.5 MiB` | Beban memori unik riil jauh lebih rendah dari penjumlahan WS mentah |
| **Clean Close (`WM_CLOSE`)** | **Berhasil (`true`)** | — | Menutup seluruh 7 proses tanpa sisa |

> [!NOTE]
> Sesuai prinsip transparansi, Resource Monitor selalu menampilkan konsumsi RAM dan CPU miliknya sendiri pada kartu **"IDE & Monitor Overhead (Terpisah)"** serta baris khusus berkategori `monitor` di tabel proses.

---

## 3. Verifikasi Akurasi Atribusi & Pemisahan Memori

### A. Pemisahan Dedicated VRAM vs Windows Shared GPU Memory
Selama pengujian simultan bersama `CASSANDRA.exe` (Gemma 4 E4B Full-VRAM D3 aktif), file log JSONL native (`data/monitor_logs/monitor_20261215.jsonl`) mencatat angka berikut:

| Kondisi | Dedicated VRAM (NVML) | Windows Shared GPU (WDDM) | RAM Sistem Bebas |
|---|---:|---:|---:|
| Sebelum CASSANDRA dijalankan | `143.8 MiB` | `4.1 MiB` | `3,717.3–3,743.3 MiB` |
| CASSANDRA Gemma Full-VRAM aktif | **`5,102.3 MiB`** | **`86.1 MiB`** | `2,853.1–2,993.5 MiB` |

- Monitor **tidak pernah** mencampur atau menyajikan Windows Shared GPU Memory (`86.1 MiB`) sebagai Dedicated VRAM (`5,102.3 MiB`).
- Bila Shared GPU melewati `500 MiB`, sistem memunculkan peringatan non-destruktif `shared_gpu_spill`.

### B. Pemisahan CASSANDRA vs Antigravity IDE (Anti Salah Atribusi)
Pada momen yang sama ketika keduanya berjalan bersamaan:
- **CASSANDRA Stack tercatat oleh Monitor JSONL:** **`961.5 MiB` WS** (cocok tepat `100.0%` dengan pengukuran `psutil` independen: `961.5 MiB` WS!).
- **Antigravity IDE tercatat terpisah oleh Monitor JSONL:** **`1,051.4–1,211.7 MiB` WS** (`20` proses Antigravity IDE), **tidak pernah** dimasukkan ke total memori CASSANDRA.
- **Launch Origin terdeteksi akurat:** `"antigravity_terminal"` saat dijalankan dari terminal IDE, dan `"standalone_windows"` saat diluncurkan dari shortcut Desktop via `explorer.exe`.

---

## 4. Verifikasi Fitur Keamanan, Ekspor & Pengujian Otomatis

- **Non-Destructive Alerts:** Mendukung 5 peringatan informasional (`low_ram_critical`, `low_ram_warning`, `high_vram_warning`, `shared_gpu_spill`, `commit_pressure`, `orphan_llama_detected`). Tidak memiliki kemampuan maupun izin membunuh proses.
- **Narrow Capabilities (`capabilities/default.json`):** Hanya `core:default` dan `dialog:allow-save` (nol izin shell execution).
- **Ekspor CSV & JSON + Ring Buffer 30 menit (`1,800` sampel):** Diverifikasi oleh unit test native Rust (`cargo test --offline`: `native_telemetry_sample_and_export_work ... ok` dalam `0.13s`).
- **Privasi Log JSONL (`data/monitor_logs/`):** Hanya berisi angka telemetri & metadata model (`ts`, `ram_avail_mb`, `dedicated_vram_mb`, `shared_gpu_mb`, `cassandra_ws_mb`, `ide_ws_mb`, `cpu_pct`, `model`, `residency`, `origin`). Nol konten percakapan maupun memori personal.

---

## 5. Status Acceptance

- **Automated Native Unit Test (`cargo test --offline`):** **PASSED**
- **Live Coexistence Validation (with `CASSANDRA.exe`):** **PASSED**
- **Manual Owner UAT (Aris membuka shortcut Start Menu / Desktop & memeriksa tampilan live):** **PENDING (menunggu verifikasi langsung oleh Aris)**
