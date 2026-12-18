# Experiment B — Qwen4-35B-A3B GSQ-RCO IQ2_S Feasibility & Hardware Gate Report

**Benchmark Series:** Runtime Model Benchmark (Qwen3.5-4B vs Qwen4-35B-A3B vs Gemma 4 E4B)  
**Branch:** `feature/qwen35-runtime`  
**Date (UTC):** `2026-12-14T18:10Z`  
**Status:** **`BLOCKED_BY_HARDWARE`** (Pre-download feasibility gate failed on 12 GB RAM + 6 GB VRAM host; complete model NOT downloaded and NOT force-loaded; Windows pagefile NOT modified)

---

## 1. Executive Verdict

`Qwen4-35B-A3B GSQ-RCO IQ2_S` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`) is **software-compatible** with CASSANDRA's installed `llama.cpp` CUDA binary (`commit 59b716523`, which natively includes `llama_model_qwen4exp`, `--ple`, `--lazy-mode`, `--cpu-moe`, and `--n-cpu-moe`), and `D:` has sufficient free disk space (`96.17 GiB`) to store the shards.

However, **the model fails the Hardware Feasibility Gate on this laptop (11.71 GiB usable RAM + 6.00 GiB VRAM)**:
- Even the smallest quantization (`IQ2_S`, 2.75 bpw) requires **`12.01 GiB` (`12.90 GB`) of active model weights** (`11.06 GiB` non-embedding weights + `0.95 GiB` BF16 `token_embd.weight` locked in host RAM), **plus `~1.0–1.8 GiB`** for KV cache, Gated DeltaNet recurrent states, compute buffers, and CUDA runtime (`~13.0–13.8 GiB` minimum total working set for text-only at 2K–4K context) — **before** counting the `20.27–38.15 GiB` n-gram table or `0.84 GiB` vision projector.
- On this machine, **actual combined available physical memory** at idle is only **`~9.87 GiB`** (`4.37 GiB` free host RAM + `~5.50 GiB` usable GPU VRAM; typical free host RAM observed across sessions is `3.20–5.10 GiB`). Even theoretical maximum host RAM + VRAM across the entire OS (`11.71 GiB` RAM + `5.50 GiB` usable VRAM) cannot hold Windows 11 + CASSANDRA desktop + `13.0–13.8 GiB` of active weights and runtime buffers without exhausting physical RAM and inducing severe pagefile/SSD thrashing.
- In accordance with Section 3 of the benchmark specification:
  1. The complete model was **NOT downloaded or force-loaded**.
  2. The Windows pagefile was **NOT increased or altered**.
  3. All live inference metrics (load time, TTFT, tok/s, quality) are explicitly recorded as **`BLOCKED_BY_HARDWARE` / `NOT EXECUTED`** — **zero numbers were fabricated**.

---

## 2. Actual Local Measurements (Hardware & Installed Runtime)

All values in this section were **directly measured on this host** via `GlobalMemoryStatusEx`, `shutil.disk_usage`, `nvidia-smi`, `llama-server.exe --help`, and binary symbol inspection of `tools/llama.cpp/libllama.dll`.

### 2.1 Host Hardware & Memory Telemetry

| Resource | Measured Value | Notes |
|---|---:|---|
| CPU | Intel 14-core / 20-thread (`Family 6 Model 183 Stepping 1`) | Windows 11 AMD64 |
| Total Physical RAM | **`11.71 GiB`** (`11,996 MiB` / `12,578,578,432 B`) | Usable physical RAM |
| Measured Idle Used RAM | `7.34 GiB` (`7,519 MiB`, `62%` load) | Typical session range before LLM load: `6.6–8.3 GiB` |
| Measured Idle Available RAM | **`4.37 GiB`** (`4,477 MiB`) | Observed session range across Experiment A & B: `3.20–5.10 GiB` |
| Total Windows Commit Limit (RAM + Pagefile) | `33.50 GiB` (`34,304 MiB`) | Unmodified OS-managed pagefile (`~21.79 GiB`) |
| Available Windows Commit | `15.91 GiB` (`16,297 MiB`) | Used commit at idle: `17.59 GiB` (`18,007 MiB`) |
| GPU VRAM (RTX 3050 6 GB Laptop) | **`6,144 MiB`** (`6.00 GiB`) total · **`6,002 MiB`** (`5.86 GiB`) free | Driver `581.86`; practical safe ceiling `~5.3–5.6 GiB` (WDDM margin) |
| Disk Free Space (`C:` / `D:`) | `C: 40.87 GiB` free / `D: 96.17 GiB` free | Sufficient disk capacity on `D:` for shards |

### 2.2 Installed `llama.cpp` Runtime Compatibility Audit

| Capability Checked | Status | Local Evidence |
|---|---|---|
| Binary Version | **Verified** | `tools/llama.cpp/llama-server.exe` — `1.1.0-dev (build 1, commit 59b716523)`, Clang 18.1.8, CUDA 12 (`ggml-cuda.dll`) |
| Qwen4 Architecture (`qwen4`) | **Supported** | `libllama.dll` contains 58 `qwen4` symbol matches: `llama_model_qwen4exp`, `build_layer_attn_linear`, `build_attn_qsa`, `build_qsa_sel`, `llm_graph_input_kpool`, `build_hc_mix`, `llm_graph_input_qwen4exp_ple`, `build_inp_ple`, `graph_mtp` |
| Quantization Formats Used by `IQ2_S` | **Supported** | Standard GGUF scalar quants (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`) confirmed present in `libllama.dll` |
| Partial MoE CPU/GPU Offloading | **Supported** | Confirmed in `llama-server.exe --help`: `-cmoe` (`--cpu-moe`), `-ncmoe N` (`--n-cpu-moe N`), `--moe-cache-mib N`, `--moe-cache-cpu-share F`, `-ot` (`--override-tensor`) |
| Extra Shard / N-Gram Table (`--ple`) | **Supported** | Confirmed in `llama-server.exe --help`: `--ple, --shard FNAME,...` |
| On-Demand Disk Reading (Lazy `mmap`) | **Supported** | Confirmed in `llama-server.exe --help`: `-lzm, --lazy-mode [on\|auto]` ("on-demand reading of certain tensors, for example per-layer embeddings ... auto: on, but only for tensors larger than 4 GiB, requires mmap") |

**Software Compatibility Conclusion:** `tools/llama.cpp` does **not** block `Qwen4-35B-A3B`. The blocker is strictly physical RAM + VRAM capacity.

---

## 3. Repository Specifications (Verified From HuggingFace API & Official README)

All specifications in this section come directly from **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`** at revision **`5ad37d0645bfce69cab202c1077fad1243e25bed`** (Apache 2.0, ungated). None of the model weights were downloaded locally.

### 3.1 Architecture Summary (Repo Specification)

- **Base Model:** `Qwen/Qwen4-35B-A3B` — Sparse Mixture-of-Experts with **35B parameters (`3B` active per token)** plus a **20.5B-parameter n-gram embedding table** (`160,003,584 × 128`).
- **Layer Topology:** 40 layers combining 30 Gated DeltaNet linear-attention layers and 10 Qwen Sparse Attention layers (3:1 repeating pattern); **256 routed experts per layer** (8 active per token) + 1 shared expert; 1M context window.
- **Quantization Method (GSQ-RCO `IQ2_S`):** Non-uniform mixed-precision GGUF targeting `2.75 bpw` over `34.53B` weights (excluding BF16 token embedding, n-gram table, and MTP layer). Routed experts span `IQ1_S` through `IQ3_S`; dense attention & `output.weight` span `IQ4_XS` through `Q6_K`; shared experts stay `Q8_0`; token embedding stays `BF16`.

### 3.2 Exact File Requirements & Disk Footprint (Repo Specification)

| File (Revision `5ad37d0645bf...`) | Role | Exact Size (Bytes) | Size (GiB / GB) | SHA256 (HuggingFace LFS) |
|---|---|---:|---:|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | **Mandatory** main shard (`00001-of-00002`) | `13,386,391,840` | **`12.47 GiB`** (`13.39 GB`) | `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` | **Mandatory** 2nd shard (compact n-gram option; `--ple` or `00002-of-00002`) | `21,760,487,616` | **`20.27 GiB`** (`21.76 GB`) | `537fac733dd303202d4d35e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | Alternative 2nd shard (recommended full-precision n-gram table) | `40,960,917,696` | **`38.15 GiB`** (`40.96 GB`) | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | Optional vision projector (`--mmproj`) | `902,822,048` | `0.84 GiB` (`0.90 GB`) | `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a` |

- **Internal Weight Breakdown of `IQ2_S-00001-of-00002.gguf` (per Repo README):**
  - Non-embedding active model weights (`On GPU` with `-ngl 99`): **`11.88 GB`** decimal = **`~11.06 GiB` (`11,330 MiB`)**.
  - `token_embd.weight` (`BF16`, `248,320 × 2048`): **`1.02 GB`** decimal = **`~0.95 GiB` (`973 MiB`)** — always placed in host system RAM by `llama.cpp`, regardless of `-ngl`.
  - MTP speculative decoding layer (`Q4_K` + `BF16` indexer): **`0.49 GB`** decimal = **`~0.46 GiB` (`467 MiB`)** — skipped unless `--spec-type draft-mtp` is set.
- **Total Disk Space Required:**
  - Minimum text-only (`IQ2_S` + `ngram-Q8_0`): **`32.74 GiB`** (`35.15 GB`).
  - Recommended text-only (`IQ2_S` + `ngram-BF16`): **`50.62 GiB`** (`54.35 GB`).
  - With vision (`+ mmproj-BF16`): **`33.58 GiB`** (`Q8_0`) or **`51.46 GiB`** (`BF16`).
- **Upstream Reported Quality (Repo Specification — NOT measured locally, measured by ISTA-DASLab at `reasoning_effort=xhigh` on H200 with BF16 n-gram):** Task avg `72.31` vs `75.91` BF16 base (`95.3%` recovery across AIME25, GPQA-D, LCB v6, TB 2.1, DeepSWE 1.1).

---

## 4. Estimated Resource Requirements & Hardware Feasibility Gate Analysis

All numbers in this section are **engineering estimates** combining the exact repository tensor sizes (Section 3) with our measured host memory budgets (Section 2).

### 4.1 Minimum Practical Resident Memory Estimate (Text-Only, 2K–4K Context, No MTP)

| Memory Component | Placement | Estimated Size |
|---|---|---:|
| Active non-embedding weights (`34.53B` @ 2.75 bpw) | VRAM +/or Host RAM | `~11.06 GiB` (`11,330 MiB`) |
| `token_embd.weight` (`BF16`, mandatory CPU input layer) | Host RAM (always) | `~0.95 GiB` (`973 MiB`) |
| KV Cache (10 sparse layers) + DeltaNet recurrent state (30 linear layers) + compute scratch + CUDA context (`ctx=2048–4096`) | VRAM + Host RAM | `~1.00 – 1.80 GiB` |
| N-gram table (`20.27 GiB` Q8_0 or `38.15 GiB` BF16) | SSD `mmap` (`--lazy-mode auto`) | `~0.10 – 0.50 GiB` OS page-cache working pages |
| **Total Minimum Practical Working Set (Text-Only)** | **Combined VRAM + Host RAM** | **`~13.1 – 14.3 GiB`** |
| **Additional Vision Footprint (`mmproj-BF16` + vision buffers)** | VRAM or Host RAM | **`+1.0 – 1.3 GiB`** (`~14.1 – 15.6 GiB` total) |

### 4.2 Strategy-by-Strategy Feasibility Evaluation on This Laptop

| Execution Strategy | Required VRAM | Required Host RAM (Process) | Host Available Budget | Verdict |
|---|---:|---:|---|---|
| **1. Full GPU Offload (`-ngl 99`)** | `~11.9 – 12.3 GiB` | `~1.3 – 1.8 GiB` | VRAM free: `5.86 GiB` (`6,002 MiB`) | **IMPOSSIBLE** — Exceeds RTX 3050 6 GB VRAM by **`~6.0–6.4 GiB`** (instant CUDA OOM). |
| **2. Partial MoE CPU/GPU Offload (`--n-cpu-moe N` / `-ot`)** | `~5.0 – 5.5 GiB` (saturated RTX 3050) | **`~7.6 – 8.5 GiB`** (`~6.06 GiB` spilled experts + `0.95 GiB` `token_embd` + compute/overhead) | Free Host RAM: **`4.37 GiB`** (`3.2–5.1 GiB` typical); Total physical RAM: `11.71 GiB` | **BLOCKED** — Host RAM demand exceeds available physical RAM by **`~3.2–4.5 GiB`** (`~15.0–16.0 GiB` total system RAM demand vs `11.71 GiB` installed). Triggers immediate Windows paging and violates the OOM/stability guard (`AvailPhys < 256 MiB`). |
| **3. All MoE on CPU (`--cpu-moe`)** | `~1.8 – 2.5 GiB` | **`~10.5 – 11.5 GiB`** | Free Host RAM: **`4.37 GiB`** | **BLOCKED** — Nearly equals the laptop's entire physical RAM (`11.71 GiB`) before OS or CASSANDRA desktop processes. |
| **4. SSD Streaming (`mmap` over main weights + n-gram)** | `~5.0 GiB` (partial GPU) | Exceeds physical RAM -> **OS page-fault thrashing** | Only `~4.4 GiB` free RAM for `~7.6+ GiB` host-resident weights | **IMPRACTICAL & UNSAFE** — See Section 4.3 below. |

### 4.3 Why SSD Streaming Is Supported for the N-Gram Table, But NOT Practical for MoE Expert Weights

A crucial architectural distinction separates `Qwen4-35B-A3B`'s two memory-mapped structures:
1. **N-gram table (`--lazy-mode auto`, `20.27–38.15 GiB`) — Practical on SSD:** Each token performs a **single sparse row lookup** (`256 bytes` at BF16 / `~128 bytes` at Q8_0), so disk I/O per token is negligible.
2. **Routed MoE Expert Weights (`~6.06+ GiB` spilled to Host RAM) — NOT Practical to Stream from SSD:** Every single generated token activates **8 of 256 experts across all 40 layers** (320 expert matrix reads per token, ~3B active weights ≈ `~1.0–1.5 GiB` read per token, rotating across nearly the full `11.06 GiB` expert pool over a short multi-sentence turn). Because host free RAM (`~4.37 GiB`) is `~3.2–4.5 GiB` smaller than the required host-resident expert working set (`~7.6–8.5 GiB`), relying on OS `mmap` paging causes **continuous hard page-fault thrashing from SSD on every token**:
   - Generation speed collapses from interactive rates (`~45 tok/s` on `Qwen3.5-4B`) into **sub-1 to ~1–2 tok/s** I/O-bound stalls.
   - Windows physical RAM saturates to `~98–100%` (`AvailPhys < 256 MiB`), causing desktop/PySide6 UI freezes, heavy pagefile writes (`C:` drive wear + commit exhaustion risk), and sustained system instability.
   - Attempting to mask this by enlarging the Windows pagefile is explicitly prohibited by the benchmark rules and would still not fix physical RAM thrashing.

### 4.4 Hardware Needed to Run `Qwen4-35B-A3B GSQ-RCO IQ2_S` Practically

- **Minimum viable Windows workstation (partial CPU/GPU MoE offload):** **24–32 GB system RAM** + **6–8 GB VRAM** + fast NVMe SSD (`>= 35–55 GB` free).
- **Recommended full-GPU configuration (`-ngl 99`):** **16 GB+ VRAM** (e.g., RTX 4060 Ti 16 GB / RTX 4080 16 GB / RTX 3090 24 GB) + **16–32 GB system RAM** + fast NVMe SSD.

---

## 5. Unexecuted Benchmark Tests (No Fabricated Metrics)

Per the Hardware Feasibility Gate, **no live inference tests were executed** for `Qwen4-35B-A3B GSQ-RCO IQ2_S`.

| Metric / Prompt Suite | Result | Reason |
|---|---|---|
| Model Load Time (2K / 4K context) | `BLOCKED_BY_HARDWARE` | Minimum practical memory (`~13.1–14.3 GiB`) exceeds host physical budget (`4.37 GiB` free RAM + `5.86 GiB` free VRAM) |
| Time to First Token (TTFT) | `NOT EXECUTED` | Blocked by hardware feasibility gate |
| Prompt Processing Speed (tok/s) | `NOT EXECUTED` | Blocked by hardware feasibility gate |
| Generation Speed (tok/s) | `NOT EXECUTED` | Blocked by hardware feasibility gate |
| Peak RAM / Peak VRAM (Live) | `NOT EXECUTED` | Blocked by hardware feasibility gate |
| Prompts A–E (Indonesian, Reasoning, Coding, Tool Calling, Memory Attribution) | `NOT EXECUTED` | Blocked by hardware feasibility gate |
| Vision Prompts F1–F4 (`mmproj-Qwen4-35B-A3B-BF16.gguf`) | `NOT EXECUTED` | Blocked by hardware feasibility gate (`+0.84 GiB` weights further worsens memory deficit) |
| Production Artifacts / `cassandra.db` / Pagefile Modified? | **NO** | Zero model files downloaded; zero production or OS settings changed |
