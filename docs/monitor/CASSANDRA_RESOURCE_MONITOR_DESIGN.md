# CASSANDRA Resource Monitor — Technical Design Specification

**Project:** CASSANDRA  
**Milestone:** Next Phase — Milestone 3 (Standalone Resource Monitor)  
**Workspace:** `apps/resource-monitor/`  
**Target Platform:** Windows 11 (x64, independently launchable from Windows Start Menu)

---

## 1. Purpose & Design Invariants

**CASSANDRA Resource Monitor** is a standalone, ultra-lightweight Windows desktop application (Tauri 2 + native Rust monitoring backend) that measures real Windows system RAM, per-process memory, Dedicated GPU VRAM, and Windows Shared GPU Memory independently of Antigravity IDE.

### Hard Constraints
1. **Zero AI / Model Overhead:** Never loads any LLM, embedding model, Python interpreter, or external network connection.
2. **Local-Only & Non-Destructive:** All data stays local; alerts **inform** the user and **never** terminate CASSANDRA or any other application.
3. **Honest GPU Accounting:** Dedicated VRAM and Windows Shared GPU Memory are always measured and displayed as **separate** metrics — Shared GPU Memory is never presented as Dedicated VRAM.
4. **Honest Parent-Process Attribution:** Launching CASSANDRA from an Antigravity terminal does NOT convert CASSANDRA's physical memory into Antigravity's private memory. The monitor displays Antigravity, CASSANDRA UI, CASSANDRA Core, `llama-server.exe`, `EmbeddingGemma`, and the Monitor itself as **distinct process rows** plus independent total system metrics.

---

## 2. Native Windows Monitoring Engine (`apps/resource-monitor/src-tauri/src/monitor.rs`)

| Telemetry Domain | Primary Native Windows API | Exact Metrics Collected | Fallback / Cross-Check |
|---|---|---|---|
| **System RAM & Commit** | `kernel32.dll` → `GlobalMemoryStatusEx` (`MEMORYSTATUSEX`) | Total Physical RAM, Available Physical RAM, Used Physical RAM, Memory Load (%), Pagefile/Commit Total, Commit Used, Commit Available (kept strictly separate from Physical RAM). | None needed (native kernel call, `< 0.05 ms`). |
| **Per-Process Memory & Identity** | `kernel32.dll` / `psapi.dll` → `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`, `K32GetProcessMemoryInfo` (`PROCESS_MEMORY_COUNTERS_EX`), `GetProcessTimes`, `QueryFullProcessImageNameW` | PID, Process Name, Exact Executable Path, Creation Timestamp (`FILETIME`), Working Set Size, Private Usage (Commit Charge), Peak Working Set, CPU % delta. | `CreateToolhelp32Snapshot` for process enumeration. |
| **GPU Dedicated vs Shared Memory & Budget** | `dxgi.dll` → `CreateDXGIFactory1` / `IDXGIAdapter3::QueryVideoMemoryInfo` + `gdi32.dll` → `D3DKMTQueryStatistics` (Type 3 `SEGMENT`: `seg 1` Dedicated `6,002 MiB`, `seg 0 + seg 2` Shared System/Aperture) | Adapter Name, Dedicated Total/Committed/Resident VRAM, Windows Shared GPU Committed/Resident Memory, DXGI Dedicated & Shared Budgets. | Cross-checked against NVML. |
| **NVIDIA Utilization & Per-Process GPU Memory** | Dynamic `nvml.dll` (`LoadLibraryW("nvml.dll")`, zero static link dependency) → `nvmlDeviceGetMemoryInfo`, `nvmlDeviceGetUtilizationRates`, `nvmlDeviceGetComputeRunningProcesses_v3`, `nvmlDeviceGetGraphicsRunningProcesses_v3` | NVIDIA Device Name, FB Total/Used/Free, GPU Utilization %, Per-PID GPU VRAM allocation (`usedGpuMemory`). | Optional `nvidia-smi` fallback ONLY if `nvml.dll` fails to load. |

---

## 3. Verified CASSANDRA Process Identification (PID-Reuse Safe)

1. **Primary Source — Protected Runtime PID Registry (`data/runtime_pids.json`):**
   - CASSANDRA's runtime (`core/process_registry.py`) atomically publishes active component records:
     - `cassandra_ui` (Tauri desktop executable or PySide6 process)
     - `cassandra_core` (Python/Rust core backend)
     - `llama_server` (Primary Gemma / Vision / Qwen `llama-server.exe`)
     - `embedding_server` (`EmbeddingGemma-300M` `llama-server.exe --embeddings`)
     - Any explicitly registered child process + lifecycle event log (`model_loaded`, `model_unloaded`, `rag_query`, `embedding_active`, `inference_turn`).
2. **PID-Reuse Protection:** Before attributing any PID to CASSANDRA, Rust verifies BOTH:
   - Exact executable path (`QueryFullProcessImageNameW`) matches the recorded `exe_path` (case-insensitive normalized).
   - Process creation timestamp (`GetProcessTimes` `FILETIME` converted to epoch seconds) matches the recorded `create_time_unix` within `±2.0 s`.
   - If a PID exited or was recycled by Windows for another program, it is marked terminated immediately and removed from active CASSANDRA totals.
3. **Antigravity Separation:** Unrelated Antigravity processes (`Antigravity.exe` / language servers) are tracked separately in an optional comparison row labeled **`Antigravity IDE (Separate)`** and are **never** summed into `CASSANDRA Total Memory`. If a development launcher happens to run under an Antigravity parent PID, it is labeled strictly by its actual executable identity and parent tag (`parent: Antigravity` vs `parent: explorer.exe (Start Menu)`).

---

## 4. Dashboard Interface & Controls

1. **Overview Cards:** System RAM Total / Used / Available (+ separate Commit/Pagefile line), CASSANDRA Total Memory (Working Set & Private), Dedicated GPU VRAM (Used / Free / Budget + GPU Util %), Windows Shared GPU Memory (separate card with spillover indicator).
2. **Live Process Table:** `CASSANDRA UI`, `Core Backend`, `llama-server`, `EmbeddingGemma`, `Resource Monitor (Self)`, plus `Antigravity IDE (Separate)` showing `Process`, `Role / Origin`, `PID`, `Working Set`, `Private Memory`, `Peak WS`, and `GPU VRAM`.
3. **Live Charts (`60s` / `5m` / `30m` windows):** Lightweight SVG/Canvas multi-series charts for System RAM, CASSANDRA RAM, Dedicated GPU VRAM, Shared GPU Memory, and Per-Process Memory — configurable sampling cadence (`500 ms`, `1 s` default, `2 s`, `5 s`).
4. **Session & Lifecycle View:** Displays active model & residency (`Full-VRAM` vs `Hybrid`), RAM before/after model load, Peak RAM & Peak VRAM, model load/unload history, and live RAG / Embedding / Inference activity indicators from `runtime_pids.json`.
5. **Non-Destructive Alerts:** Configurable thresholds for Low Available RAM (`< 1,000 MiB`), High Dedicated VRAM (`> 5,400 MiB`), Shared GPU Memory Growth (`> +350 MiB`), Unexpected Process Memory Growth, Inference Process Termination, and Telemetry Unavailable — informational banners only.
6. **Export & Local Logging:** One-click CSV & JSON session export + optional lightweight local JSONL log in `data/monitor_logs/`.
