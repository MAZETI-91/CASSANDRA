# CASSANDRA — Gemma 4 E4B Full-VRAM Residency Feasibility Report (`GEMMA4-FULL-VRAM-EXPERIMENT`)

**Project:** CASSANDRA  
**Branch:** `feature/qwen35-runtime` *(existing RUNTIME integration branch — all existing production & Gemma profiles preserved untouched)*  
**Date (UTC):** `2026-12-14T20:28Z`  
**Hardware:** Intel Core i7-13650HX (14-core / 20-thread), `11,995.87 MiB` (`11.71 GiB`) usable RAM, **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`6,144 MiB` total / `6,002 MiB` usable FB VRAM, `142 MiB` firmware reserved, Driver `581.86`, CUDA `13.0`), Windows 11 AMD64  
**Inference Runtime:** `tools/llama.cpp/llama-server.exe` — `version: 1.1.0-dev (build 1, commit 59b716523) | Clang 18.1.8 Windows AMD64`  
**Model Artifact:** `models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf` (`4,977,171,584 B` / `4,746.60 MiB`, `720` tensors, SHA256 `85a896a0...4cd1fab87`)  
**Isolated Experimental Profile:** `configs/experimental_gemma4_full_vram_profile.json` *(existing `configs/app_config.json` and `configs/experimental_model_profiles.json` unmodified)*

---

## Executive Verdict Summary

| Experiment / Scope | Classification | Key Measured Proof |
|---|---|---|
| **Experiment A — Baseline Control (`--lazy-mode on`)** | `SUCCESS_PARTIAL_GPU_RESIDENT` | `CUDA0 = 2,883.51 MiB`, `CPU_Mapped = 360.00 + 1,848.00 = 2,208.00 MiB`, `DedVRAM = 3,159 MiB`, `MinRAM = 285.1 MiB`, `PeakRSS = 3,629.9 MiB`, `splits = 2`. |
| **Experiment B1 — PLE Override + `--lazy-mode on`** | `BLOCKED_BY_LLAMA_CPP_PLACEMENT` | `--lazy-mode on` overrides `-ot per_layer_token_embd\.weight=CUDA0`; PLE stayed `CPU_Mapped = 1,848.00 MiB`. |
| **Experiment B2 / B2b — PLE Override + `--lazy-mode off` (`mmap`)** | `BLOCKED_BY_RUNTIME` *(host RAM `mmap` upload spike)* | `CUDA0` accepted PLE (`4,731.51 MiB`), but Windows `mmap` page-cache working set spiked RSS to `4,384.4 MiB`, tripping the `180 MiB` RAM safety abort (`122.2–178.9 MiB` free) during upload. |
| **Experiment B3 — PLE Override + `--lazy-mode off --load-mode dio`** | `SUCCESS_PARTIAL_GPU_RESIDENT` | `CUDA0 = 4,731.51 MiB` (PLE resident on GPU!), `CUDA_Host = 360.00 MiB` (`token_embd` pinned host), `DedVRAM = 5,017 MiB`, `MinRAM = 3,599.4 MiB`, `gen = 44.56 tok/s`. |
| **Experiment C1 — Token Embedding Override (`token_embd\.weight=CUDA0`)** | `SUCCESS_PARTIAL_GPU_RESIDENT` | **Zero extra VRAM!** Reused tied `output.weight` in `CUDA0` (`2,883.51 MiB` unchanged), eliminating `360.00 MiB` `CPU_Mapped` copy; PLE remained `1,848.00 MiB` `CPU_Mapped`. |
| **Experiment D0 — Combined Override + `--lazy-mode on`** | `SUCCESS_PARTIAL_GPU_RESIDENT` | `token_embd` moved to `CUDA0` (`0 MiB` extra VRAM), but `--lazy-mode on` blocked PLE GPU placement (`CPU_Mapped = 1,848.00 MiB`). |
| **Experiment D1 — Combined Full-VRAM (`ctx=2048, b=128, ub=64`, `dio`)** | **`SUCCESS_FULL_GPU_RESIDENT`** | `CUDA0 = 4,731.51 MiB`, `CPU_Mapped = 0`, `CUDA_Host model = 0`, `splits = 1`, `DedVRAM = 4,931 MiB` (`1,071 MiB` free), `WDDM Shared = 84.3 MiB`, `MinRAM = 3,762.8 MiB`, `PeakRSS = 722.9 MiB`, `gen = 44.89 tok/s`. |
| **Experiment D2 — Combined Full-VRAM (`ctx=4096, b=128, ub=64`, `dio`)** | **`SUCCESS_FULL_GPU_RESIDENT`** | `CUDA0 = 4,731.51 MiB`, `splits = 1`, `DedVRAM = 4,965 MiB` (`1,037 MiB` free), `WDDM Shared = 84.3 MiB`, `MinRAM = 3,717.8 MiB`, `PeakRSS = 723.0 MiB`, `gen = 44.79 tok/s`. |
| **Experiment D3 — Combined Full-VRAM (`ctx=4096, b=256, ub=128`, `dio`)** | **`SUCCESS_FULL_GPU_RESIDENT`** | `CUDA0 = 4,731.51 MiB`, `splits = 1`, `DedVRAM = 4,979 MiB` (`1,023 MiB` free), `WDDM Shared = 86.3 MiB`, `MinRAM = 3,706.7 MiB`, `PeakRSS = 725.3 MiB`, `gen = 44.75 tok/s`. |
| **Experiment D4 — Combined Full-VRAM (`ctx=4096, b=512, ub=256`, `dio`)** | **`SUCCESS_FULL_GPU_RESIDENT`** | `CUDA0 = 4,731.51 MiB`, `splits = 1`, `DedVRAM = 5,007 MiB` (`995 MiB` free), `WDDM Shared = 90.3 MiB`, `MinRAM = 3,659.4 MiB`, `PeakRSS = 729.1 MiB`, `gen = 44.79 tok/s`; beats baseline on `1,817`-tok prefill (`3,083.6` vs `3,021.0 tok/s`). |
| **Full-Stack CASSANDRA Coexistence (`D3` + PySide6 + EmbeddingGemma + Rust + RAG)** | **`SUCCESS_FULL_GPU_RESIDENT`** | Simultaneous `PySide6 (113.6 MiB)` + `Full-VRAM Gemma (913–1,017 MiB RSS)` + `EmbeddingGemma-300M (346.2 MiB CPU)` left **`2,718.0–3,015.4 MiB` free RAM** (vs `962.5–986.8 MiB` hybrid Gemma), `DedVRAM = 4,991 MiB`, `WDDM Shared = 86.3 MiB` (zero spillover), full-stack gen **`40.7–42.0 tok/s`**. |
| **Full-VRAM Vision Mode (`mmproj-F16.gguf`)** | **`BLOCKED_BY_VRAM`** | Text Full-VRAM (`4,931–5,007 MiB`) leaves `995–1,071 MiB` usable FB VRAM, which is below `mmproj-F16.gguf` worst-case buffer + compute (`1,095.92 + 143.65 ≈ 1,240 MiB` → `~6,171–6,247 MiB > 6,002 MiB`). Hybrid Vision profile preserved untouched. |
| **Alternative Lower Quantization (`Q4_0` / `Q3_K_M`)** | `NOT_TESTED` *(unnecessary for Text)* | Q4_K_M Text already fits 100% in dedicated VRAM with `~1.0 GiB` VRAM headroom and `~2.7–3.8 GiB` host RAM free; no quality downgrade needed. |

---

## 1. Existing Baseline & GGUF Tensor Inventory

Direct binary header inspection of `gemma-4-E4B-it-Q4_K_M.gguf` (`4,746.60 MiB`, `720` tensors) shows the exact composition of all weights:

| Tensor Group | GGML Type | Shape | Exact Size | Baseline Placement (`--lazy-mode on`) |
|---|---|---|---:|---|
| `blk.0.*` – `blk.41.*` (42 transformer blocks) | Mixed `Q4_K`/`Q5_K`/`Q6_K`/`F32` | — | `2,471.00 MiB` | `CUDA0` |
| `per_layer_model_proj.weight` | `BF16` | `(2560, 10752)` | `52.50 MiB` | `CUDA0` |
| `output_norm.weight`, `per_layer_proj_norm.weight`, `rope_freqs.weight` | `F32` | `(2560,)` / `(256,)` | `0.01 MiB` | `CUDA0` |
| Tied `output.weight` (duplicate of `token_embd.weight`) | `Q4_K` | `(2560, 262144)` | `360.00 MiB` | `CUDA0` *(explains `2,471 + 52.5 + 360 = 2,883.51 MiB`)* |
| **`token_embd.weight`** *(target #1)* | **`Q4_K`** | `(2560, 262144)` | **`360.00 MiB`** | `CPU_Mapped` |
| **`per_layer_token_embd.weight`** *(target #2)* | **`Q5_K`** | `(10752, 262144)` | **`1,848.00 MiB`** | `CPU_Mapped` (lazy read) |
| **Total Unique Tensor Payload** | — | — | **`4,731.51 MiB`** | `2,883.51 MiB` `CUDA0` + `2,208.00 MiB` `CPU_Mapped` *(360 MiB duplicated!)* |

---

## 2. Current `llama.cpp` Runtime Support Findings (Commit `59b716523`)

Inspected via `llama-server.exe --version`, `--list-devices`, `--help`, and live `--verbosity 5` debug logs:

1. **Compute Devices:** `CUDA0: NVIDIA GeForce RTX 3050 6GB Laptop GPU (6143 MiB, 5154 MiB free)` (`cudaMemGetInfo` reports `5,154 MiB` WDDM budget vs `6,002 MiB` usable FB memory in `nvidia-smi`).
2. **Buffer Override Support (`-ot` / `--override-tensor`):** Fully supported using comma-separated `<regex>=<buffer_type>` entries, e.g. `-ot "token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0"`.
3. **Critical Interaction #1 — `--lazy-mode on` Overrides `-ot` for PLE:** When `--lazy-mode on` is active, `llama.cpp` intercepts `per_layer_token_embd.weight` (`add: tensor per_layer_token_embd.weight (size = 1848 MiB) lazy read enabled`) and pins it to `CPU_Mapped` **even when `-ot per_layer_token_embd\.weight=CUDA0` is supplied**. `--lazy-mode off` is strictly required for PLE to honor `-ot ...=CUDA0`.
4. **Critical Interaction #2 — Tied `token_embd.weight` Sharing:** Moving `token_embd.weight` to `CUDA0` does **not** allocate an extra `360 MiB` in VRAM; `llama.cpp` reuses the already-offloaded tied `output.weight` (`CUDA0 model buffer size` stays `2,883.51 MiB` in Experiment C1 and `4,731.51 MiB` in Experiments D1–D4), saving `360 MiB` of host RAM at **zero VRAM cost**.
5. **Critical Interaction #3 — Windows `mmap` vs Native DirectIO (`--load-mode dio`):**
   - With default `mmap` (`--load-mode auto`) and `--lazy-mode off`, uploading all `4,731.51 MiB` into `CUDA0` maps the entire GGUF file into Windows's process working set (`PeakRSS = 4,333–4,384 MiB`), causing a transient host RAM dip to `122–179 MiB` on a 12 GB laptop (`BLOCKED_BY_RUNTIME` by our `180 MiB` RAM safety guard).
   - `llama.cpp` commit `59b716523` **natively supports Windows unbuffered DirectIO** (`init_direct_io: file '...gemma-4-E4B-it-Q4_K_M.gguf' opened with unbuffered I/O (alignment: 4096 bytes)`). `--load-mode dio` streams weights directly into `CUDA0` via a temporary `~256 MiB` staging transfer buffer that is immediately released, keeping steady-state `llama-server.exe` RSS at **`497–503 MiB`** at load (`~723–816 MiB` after generation) without pinning host model buffers (`CUDA_Host model buffer = 0 MiB`)!
6. **Critical Interaction #4 — `-fit off`:** Because Windows WDDM reports `5,154 MiB` initial `cudaMemGetInfo` free memory while `-fit on` (default) enforces a `1,024 MiB` target free margin (`5,154 - 1,024 = 4,130 MiB < 4,731 MiB`), `-fit off` is required so `common_fit_params` does not interfere with intentional GPU-resident tensor placement.

---

## 3. Exact Server Arguments Tested

Common shared flags across all isolated runs (`--host 127.0.0.1 --port 12360 -ngl 99 -np 1 --jinja --reasoning off -fa auto -cram 512 --no-webui --no-mmproj --verbosity 4/5`):

| Run ID | `-c` | `-b` / `-ub` | `--lazy-mode` | `--load-mode` | `-fit` | `-ot` (`--override-tensor`) |
|---|---:|---|---|---|---|---|
| `exp_a_baseline` | `4096` | `512 / 256` | `on` | `auto` | *(default `on`)* | *(none)* |
| `exp_b1_ple_lazy_on` | `4096` | `512 / 256` | `on` | `auto` | *(default `on`)* | `per_layer_token_embd\.weight=CUDA0` |
| `exp_b2_ple_lazy_off` / `b2b` | `4096` | `512 / 256` | `off` | `auto` | `off` | `per_layer_token_embd\.weight=CUDA0` |
| `exp_b3_ple_dio` | `4096` | `512 / 256` | `off` | `dio` | `off` | `per_layer_token_embd\.weight=CUDA0` |
| `exp_c1_embd_lazy_on` | `4096` | `512 / 256` | `on` | `auto` | `off` | `token_embd\.weight=CUDA0` |
| `exp_d0_combined_lazy_on` | `2048` | `128 / 64` | `on` | `auto` | `off` | `token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0` |
| `exp_d1_full_vram_c2048_b128` | `2048` | `128 / 64` | `off` | `dio` | `off` | `token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0` |
| `exp_d2_full_vram_c4096_b128` | `4096` | `128 / 64` | `off` | `dio` | `off` | `token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0` |
| `exp_d3_full_vram_c4096_b256` | `4096` | `256 / 128` | `off` | `dio` | `off` | `token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0` |
| `exp_d4_full_vram_c4096_b512` | `4096` | `512 / 256` | `off` | `dio` | `off` | `token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0` |

---

## 4. Tensor-by-Tensor Placement Proof (Verbatim `--verbosity 5` Logs)

From `long_fullvram_b256.log` (identical buffer summary in `D1`–`D4` and full-stack coexistence):

```text
0.00.326.030 I init_direct_io: file '...gemma-4-E4B-it-Q4_K_M.gguf' opened with unbuffered I/O (alignment: 4096 bytes)
0.00.656.376 D create_tensor: loading tensor token_embd.weight
0.00.656.404 D tensor token_embd.weight (360 MiB q4_K) buffer type overridden to CUDA0
0.00.656.423 D create_tensor: loading tensor token_embd.weight
0.00.656.431 D tensor token_embd.weight (360 MiB q4_K) buffer type overridden to CUDA0
0.00.656.436 D create_tensor: loading tensor per_layer_token_embd.weight
0.00.656.447 D tensor per_layer_token_embd.weight (1848 MiB q5_K) buffer type overridden to CUDA0
0.00.687.020 I load_tensors:        CUDA0 model buffer size =  4731.51 MiB
0.02.390.985 I sched_reserve: graph: nodes = 1886, splits = 1, input objects = 5, input tensors = 17
```

| Tensor / Buffer | Baseline (`exp_a`) | Full-VRAM (`exp_d1`–`exp_d4`) | Proof of Residency |
|---|---:|---:|---|
| `token_embd.weight` (`360.00 MiB`, `q4_K`) | `CPU_Mapped` (`360.00 MiB`) | **`CUDA0`** (shared w/ tied output) | Explicit `--verbosity 5` override line; `0 MiB` `CPU_Mapped`. |
| `per_layer_token_embd.weight` (`1,848.00 MiB`, `q5_K`) | `CPU_Mapped` (`1,848.00 MiB`, lazy) | **`CUDA0`** (`+1,848.00 MiB`) | Explicit `--verbosity 5` override line; `CUDA0 = 4,731.51 MiB`. |
| `blk.0..41` + `per_layer_model_proj` + norms | `CUDA0` (`2,883.51 MiB` incl. output) | **`CUDA0`** | Part of `4,731.51 MiB` single `CUDA0` buffer. |
| **Total `CPU_Mapped` / `CPU` / `CUDA_Host` Model Buffer** | **`2,208.00 MiB`** | **`0.00 MiB`** | Absent from `load_tensors` summary. |
| **Total `CUDA0` Model Buffer** | `2,883.51 MiB` | **`4,731.51 MiB`** | Equals `100.00%` of GGUF unique tensor bytes. |
| **Compute Graph Splits (`sched_reserve`)** | `2` splits (CPU + CUDA0) | **`1` split (CUDA0-only)** | Zero CPU execution split in compute graph. |

---

## 5–11. Complete Memory, Shared GPU, Context/Batch & Speed Measurements

### 5.1 Isolated Experiment Matrix (Dedicated VRAM vs Windows WDDM Shared GPU Memory)

Dedicated VRAM was cross-verified via **both** `nvidia-smi` FB Memory Used and Windows kernel `D3DKMTQueryStatistics` (`seg 1`, `6,002 MiB` limit). Windows Shared GPU Memory was measured directly via `D3DKMTQueryStatistics` (`seg 0 + seg 2` aperture/system segments).

| Run | Status | Load (s) | `CPU_Mapped` / `CUDA_Host` Model | `CUDA0` Model | Peak Ded VRAM (`nvsmi` / WDDM) | WDDM Shared (Steady / Load Peak) | Host RAM Before → Min Avail | Peak Server RSS | Gen Speed (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `exp_a_baseline` | `SUCCESS_PARTIAL_GPU_RESIDENT` | `4.40 s` | `2,208.0 MiB` / `0` | `2,883.5 MiB` | `3,159 / 3,163 MiB` | `106.3 / 106.3 MiB` | `3,117 → 285.1 MiB` | `3,629.9 MiB` | `43.51` |
| `exp_b1_ple_lazy_on` | `BLOCKED_BY_LLAMA_CPP_PLACEMENT` | `3.13 s` | `2,208.0 MiB` / `0` | `2,883.5 MiB` | `3,159 / 3,163 MiB` | `106.3 / 106.3 MiB` | `4,490 → 958.1 MiB` | `3,628.1 MiB` | `44.45` |
| `exp_b2_ple_lazy_off` | `BLOCKED_BY_RUNTIME` *(RAM guard)* | — | `360.0 MiB` / `0` | `4,731.5 MiB` | `4,813 / 4,817 MiB` | `78.3 MiB` | `4,610 → 122.2 MiB` *(abort)* | `4,384.4 MiB` | — |
| `exp_b2b_ple_lazy_off` | `BLOCKED_BY_RUNTIME` *(RAM guard)* | — | `360.0 MiB` / `0` | `4,731.5 MiB` | `4,813 / 4,817 MiB` | `78.3 MiB` | `4,649 → 178.9 MiB` *(abort)* | `4,333.6 MiB` | — |
| `exp_b3_ple_dio` | `SUCCESS_PARTIAL_GPU_RESIDENT` | `3.31 s` | `0` / `360.0 MiB` | `4,731.5 MiB` | `5,017 / 5,022 MiB` | `456.3 / 702.3 MiB` *(360 MiB pinned embd)* | `4,730 → 3,599.4 MiB` | `1,095.8 MiB` | `44.56` |
| `exp_c1_embd_lazy_on` | `SUCCESS_PARTIAL_GPU_RESIDENT` | `2.83 s` | `1,848.0 MiB` / `0` | `2,883.5 MiB` | `3,159 / 3,163 MiB` | `100.3 / 100.3 MiB` | `4,636 → 822.0 MiB` | `3,623.1 MiB` | `44.20` |
| `exp_d0_combined_lazy_on` | `SUCCESS_PARTIAL_GPU_RESIDENT` | `2.65 s` | `1,848.0 MiB` / `0` | `2,883.5 MiB` | `3,083 / 3,087 MiB` | `88.3 / 88.3 MiB` | `4,443 → 832.7 MiB` | `3,611.3 MiB` | `44.43` |
| **`exp_d1_full_vram_c2048_b128`** | **`SUCCESS_FULL_GPU_RESIDENT`** | **`3.27 s`** | **`0` / `0`** | **`4,731.5 MiB`** | **`4,931 / 4,935 MiB`** (`1,071` free) | **`84.3`** / `342.3 MiB`\* | **`4,483 → 3,762.8 MiB`** | **`722.9 MiB`** | **`44.89`** |
| **`exp_d2_full_vram_c4096_b128`** | **`SUCCESS_FULL_GPU_RESIDENT`** | **`3.28 s`** | **`0` / `0`** | **`4,731.5 MiB`** | **`4,965 / 4,969 MiB`** (`1,037` free) | **`84.3`** / `342.3 MiB`\* | **`4,454 → 3,717.8 MiB`** | **`723.0 MiB`** | **`44.79`** |
| **`exp_d3_full_vram_c4096_b256`** | **`SUCCESS_FULL_GPU_RESIDENT`** | **`3.29 s`** | **`0` / `0`** | **`4,731.5 MiB`** | **`4,979 / 4,983 MiB`** (`1,023` free) | **`86.3`** / `342.3 MiB`\* | **`4,452 → 3,706.7 MiB`** | **`725.3 MiB`** | **`44.75`** |
| **`exp_d4_full_vram_c4096_b512`** | **`SUCCESS_FULL_GPU_RESIDENT`** | **`3.36 s`** | **`0` / `0`** | **`4,731.5 MiB`** | **`5,007 / 5,011 MiB`** (`995` free) | **`90.3`** / `342.3 MiB`\* | **`4,402 → 3,659.4 MiB`** | **`729.1 MiB`** | **`44.79`** |

*\*The brief `342.3 MiB` WDDM shared peak occurs only during the ~2-second DirectIO staging copy (`+256 MiB` transfer buffer) and drops immediately to `84.3–90.3 MiB` (lower than baseline's `106.3 MiB`) before serving any request. All runs recovered cleanly to `0.0 MiB` VRAM and `4.3 MiB` WDDM Shared on shutdown.*

### 5.2 Long-Prompt Throughput Benchmark (`1,817` Prompt Tokens, `ctx=4096`, Warm Rep 2)

Simulating a full CASSANDRA prompt (system persona + personal memory + Hybrid RAG context):

| Profile | Warm TTFT | Prompt Processing | Generation Speed | Host RAM Avail | Server RSS | Dedicated VRAM | WDDM Shared GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`--lazy-mode on`, `b=512, ub=256`) | `629.79 ms` | `3,021.00 tok/s` | `43.51 tok/s` | `1,003.3 MiB` | `3,623.9 MiB` | `3,159.0 MiB` | `106.3 MiB` |
| Full-VRAM `D3` (`b=256, ub=128`, `dio`) | `671.06 ms` | `2,795.07 tok/s` | **`43.58 tok/s`** | **`3,808.1 MiB`** | **`816.0 MiB`** | **`4,985.0 MiB`** | **`86.3 MiB`** |
| Full-VRAM `D4` (`b=512, ub=256`, `dio`) | **`595.79 ms`** | **`3,083.57 tok/s`** | **`43.55 tok/s`** | **`3,805.2 MiB`** | **`814.8 MiB`** | **`5,007.0 MiB`** | **`90.3 MiB`** |

**Conclusion on Speed & Shared Memory:** Full-VRAM (`D4`) is **faster** than baseline on long-prompt prefill (`+2.1%`) and TTFT (`-34 ms`), matches/exceeds generation speed (`43.55–44.89 tok/s`), cuts server RSS by **`-2,809 MiB`**, increases free host RAM by **`+2,802 MiB`**, and shows **zero WDDM shared GPU spillover** (`90.3 MiB` vs `106.3 MiB` baseline).

---

## 12. Failure Logs & Root-Cause Summary

1. **`exp_b1_ple_lazy_on` (`BLOCKED_BY_LLAMA_CPP_PLACEMENT`):**
   - Log: `0.01.225.411 I add: tensor per_layer_token_embd.weight (size = 1848 MiB) lazy read enabled` → `CPU_Mapped model buffer size = 1848.00 MiB`.
   - Root cause: `--lazy-mode on` overrides `-ot` for `per_layer_token_embd.weight`. Resolved by `--lazy-mode off`.
2. **`exp_b2_ple_lazy_off` & `exp_b2b_ple_lazy_off` (`BLOCKED_BY_RUNTIME`):**
   - Log: `RAM_SAFETY_ABORT: avail=122.2 MiB < 180.0 MiB` (and `178.9 MiB < 180.0 MiB`), `PeakRSS = 4,384.4 MiB`.
   - Root cause: Windows `mmap` caches the `4.75 GiB` file in process working set while uploading `4,731.51 MiB` to `CUDA0`, starving a 12 GB laptop with `4.6 GiB` initial free RAM. Resolved cleanly by `--load-mode dio` (native Windows unbuffered DirectIO).
3. **Full-VRAM Vision (`BLOCKED_BY_VRAM`):**
   - Math: `4,931–5,007 MiB` (Text Full-VRAM) + `1,095.92 MiB` (`mmproj-F16.gguf` worst-case buffer) + `143.65 MiB` (CUDA0 vision compute) = `6,171–6,247 MiB > 6,002 MiB` usable FB VRAM. Per Section 9, not force-loaded to avoid CUDA OOM or silent WDDM shared-memory spillover.

---

## 13. Full-Stack CASSANDRA Coexistence Result (Section 10)

Executed inside actual CASSANDRA components (`FloatingWidget`, `ChatPanel`, `ChatSessionController`, `ModelMonitoringDialog`, `InferenceEngine`, `LlamaCppBackend`, `RustMemoryScoringBackend` = `rust`, `EmbeddingGemma-300M` CPU-only, isolated SQLite memory + Hybrid FTS5/`sqlite-vec` RAG) using isolated profile `configs/experimental_gemma4_full_vram_profile.json` (`D3`: `ctx=4096, b=256, ub=128, dio, lazy=off, -fit off, -ot token_embd+PLE=CUDA0`):

| Full-Stack Lifecycle Step | Host RAM Avail | Ded VRAM (`nvsmi` / WDDM) | WDDM Shared GPU | PySide6 RSS | LLM RSS | Emb RSS |
|---|---:|---:|---:|---:|---:|---:|
| `0` — Idle PySide6 | `4,034.3 MiB` | `0.0 / 4.1 MiB` | `4.3 MiB` | `153.7 MiB` | `—` | `—` |
| `1` — Qwen3.5-4B Production loaded | `775.3 MiB` | `3,641.0 / 3,644.9 MiB` | `108.3 MiB` | `109.1 MiB` | `3,348.1 MiB` | `—` |
| `2` — Switched to **Gemma 4 Full-VRAM Text** (`11.10 s`) | **`3,767.6 MiB`** | **`4,959.0 / 4,962.9 MiB`** | **`86.3 MiB`** | `109.4 MiB` | **`499.1 MiB`** | `—` |
| `3` — After Indonesian ACI chat + Owner & Cici memory turns | **`3,284.6 MiB`** | **`4,991.0 / 4,994.9 MiB`** | **`86.3 MiB`** | `109.8 MiB` | `912.9 MiB`\* | `—` |
| `4` — After `EmbeddingGemma-300M` document ingest (coexistence) | **`3,015.4 MiB`** | **`4,991.0 / 4,994.9 MiB`** | **`86.3 MiB`** | `113.6 MiB` | `912.9 MiB` | `346.1 MiB` |
| `5` — **DURING Hybrid Local RAG + Full-VRAM Gemma generation** | **`2,718.0 MiB`** | **`4,991.0 / 4,994.9 MiB`** | **`86.3 MiB`** | `113.6 MiB` | `1,016.9 MiB`\* | `346.2 MiB` |
| `6` — After `EmbeddingGemma-300M` unload | **`2,990.3 MiB`** | `4,991.0 / 4,994.9 MiB` | `86.3 MiB` | `113.6 MiB` | `1,016.9 MiB` | `—` |
| `7` — Restored Qwen3.5-4B Production (`7.21 s`) | `936.9 MiB` | `3,641.0 / 3,644.9 MiB` | `108.3 MiB` | `90.2 MiB` | `3,347.7 MiB` | `—` |
| `8` — Final clean exit | **`4,373.3 MiB`** | **`0.0 / 4.1 MiB`** | **`4.3 MiB`** | `108.4 MiB` | `—` | `—` |

*\*The `499 → 1,017 MiB` RSS growth during multi-turn chat is solely `-cram 512` (the `512 MiB` RAM prompt cache), NOT model weights.*

### Full-Stack Functional & Speed Comparison (Hybrid Gemma vs Full-VRAM Gemma)

- **Indonesian ACI Chat Turn:** `2,104 ms`, **`41.79 tok/s`** (vs `3,188 ms`, `27.60 tok/s` hybrid — **`+51%` faster full-stack!**), natural warm tone.
- **Owner Fact (`"Aku sekarang kuliah di mana?"`):** `641 ms`, **`40.72 tok/s`** → `"Kamu kuliah di UDINUS Semarang."` (exact, zero leak).
- **Cici Fact (`"Cici kuliah di mana dan ambil jurusan apa?"`):** `925 ms`, **`40.94 tok/s`** → `"Cici kuliah di UNNES dengan mengambil program studi Kesehatan Masyarakat."` (exact, zero leak).
- **Local Hybrid RAG (`orion7_spec.txt`, FTS5 + `sqlite-vec` + RRF):** `2,221 ms`, **`42.04 tok/s`** (vs `23.99 tok/s` hybrid — **`+75%` faster!**), returned exact code `ORN-2026-DELTA` and latency `420 milidetik`.
- **Host RAM Coexistence Gain:** **`2,718.0 MiB` free RAM** under peak full-stack RAG coexistence vs **`962.5 MiB`** on Hybrid Gemma Text (**`+1,755.5 MiB` / `+1.71 GiB` more free RAM!**) and vs `775.3 MiB` on `Qwen3.5-4B` (`mmap`).

---

## 14. Vision Feasibility Assessment

- **Full-VRAM Vision with `mmproj-F16.gguf` (`944.49 MiB`, worst-case `1,095.92 + 143.65 MiB`):** **`BLOCKED_BY_VRAM`** on 6 GB RTX 3050 (`4,931–5,007 + 1,240 ≈ 6,171–6,247 MiB > 6,002 MiB` usable dedicated FB VRAM).
- **Preserved Working Path:** Keep the existing hybrid Vision profile (`gemma4-e4b-q4-k-m-vision`, `--lazy-mode on`, `4,291–4,337 MiB` peak VRAM) untouched for Gemma Vision testing (and `Qwen3.5-4B — Production` at `3,641 MiB` VRAM for everyday Vision).
- **Future Opportunity (Not Executed Here):** Because `mmproj-F16.gguf` includes an unused F16 audio encoder (`944 MiB`), a smaller quantized vision projector (e.g., `mmproj-Q8_0` `~520 MiB` if verified from a trusted repo) could potentially fit alongside Full-VRAM Text (`4,965 + ~600 ≈ 5,565 MiB < 6,002 MiB`), whereas quantizing text weights down to `Q3_K_M` is unnecessary for Text Mode. Audio remains strictly disabled.

---

## 15. Final Recommendation for Aris's Hardware

1. **Full GPU-Resident Gemma 4 E4B Text IS Technically Proven (`SUCCESS_FULL_GPU_RESIDENT`) on RTX 3050 6 GB:**
   - **Recommended Full-VRAM Text Configuration:** `-c 4096 -b 256 -ub 128 -np 1 -ngl 99 --jinja --reasoning off -fa auto -cram 512 --no-webui --no-mmproj --lazy-mode off --load-mode dio -fit off -ot "token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0"` (with `-b 512 -ub 256` also verified at `5,007 MiB` VRAM if maximum prefill speed `3,084 tok/s` is prioritized over `28 MiB` VRAM margin).
   - **Real-World Impact:** Eliminates Gemma 4 E4B's #1 weakness on a 12 GB RAM laptop! Instead of demanding `>= 3,800 MiB` free RAM and leaving only `~962 MiB` free during RAG, Full-VRAM Text runs comfortably with **`~2,718–3,768 MiB` free RAM**, **`0 MiB` CPU model weights**, **`~1,011 MiB` free dedicated VRAM**, **zero Windows shared GPU spillover**, and **`+51% to +75%` faster real full-stack response throughput** (no lazy PLE disk stalls).
   - **Trade-Off to Respect:** Requires `>= 5,200 MiB` free dedicated VRAM before load (so no heavy GPU game/3D app running concurrently) and is **Text-Only** (Vision requires switching back to `Qwen3.5-4B — Production` or hybrid `Gemma 4 E4B — Experimental / Vision`).
2. **Production & Next-Step Posture:**
   - **Keep `Qwen3.5-4B Q4_K_M` as Production Default** (lowest VRAM `3,641 MiB`, integrated Vision, proven M5.1–M6.7 reliability).
   - **Keep existing `Gemma 4 E4B — Experimental / Text` and `Vision` profiles intact** until Owner (Aris) explicitly approves replacing or adding the new **`Gemma 4 E4B — Experimental / Text (Full VRAM)`** profile (`configs/experimental_gemma4_full_vram_profile.json`) into the desktop UI dropdown!
   - *(Bonus optimization note for future consideration: testing `--load-mode dio` on `Qwen3.5-4B` in a separate experiment could likely reclaim `~2.5 GiB` of host RAM for Qwen3.5-4B too, since Qwen's `mmap` RSS is currently `3,348 MiB` even though all `33/33` layers are on `CUDA0`!)*
