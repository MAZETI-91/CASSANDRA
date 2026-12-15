# CASSANDRA Runtime Model Comparison — Qwen3.5-4B vs Qwen4-35B-A3B vs Gemma 4 E4B

**Project:** CASSANDRA  
**Branch:** `feature/qwen35-runtime`  
**Date (UTC):** `2026-12-14T18:45Z`  
**Individual Experiment Reports:**
- Experiment A (Baseline): [QWEN35_4B_BASELINE.md](QWEN35_4B_BASELINE.md) — **COMPLETED & STABLE**
- Experiment B (MoE Candidate): [QWEN4_35B_A3B_IQ2S.md](QWEN4_35B_A3B_IQ2S.md) — **`BLOCKED_BY_HARDWARE`**
- Experiment C (Multimodal Candidate): [GEMMA4_E4B_Q4KM.md](GEMMA4_E4B_Q4KM.md) — **COMPLETED (with 12 GB RAM load-headroom caveat)**

---

## 1. Exact Hardware, Runtime & Model Configurations

### 1.1 Shared Testbed & Harness

- **Host Hardware:** 13th Gen Intel Core i7-13650HX (14-core / 20-thread), **`11.71 GiB` (`11,996 MiB`) usable RAM** (typical idle free RAM `3.2–4.6 GiB`), **NVIDIA GeForce RTX 3050 6 GB Laptop GPU** (`6,144 MiB` VRAM, Driver `581.86`), Disk `D:` `96.17 GiB` free (`C:` `40.87 GiB` free), Windows 11 AMD64.
- **Inference Runtime (Identical & Unmodified):** `tools/llama.cpp/llama-server.exe` — `version: 1.1.0-dev (build 1, commit 59b716523) | built with Clang 18.1.8 for Windows AMD64`, CUDA 12 (`ggml-cuda.dll`), multimodal via `libmtmd.dll`.
- **Shared Benchmark Harness:** `scripts/benchmarks/runtime_model_benchmark.py` (isolated loopback server, 1 cold warm-up + 3 measured repetitions per prompt, `cache_prompt = false`, `temperature = 0.2`, `top_p = 0.9`, `seed = 42`, `ctx_size = 4096`, `batch_size = 512`, `ubatch_size = 256`, `-np 1`, `--jinja`, `--reasoning off`, `-fa auto`, `-cram 512`, `--image-max-tokens 512`, 5-point `psutil` + `nvidia-smi` memory monitoring at 120 ms cadence, hard RAM safety abort `< 180 MiB`).
- **Production Integrity:** `configs/app_config.json`, model registry, `models/gguf/qwen35-4b/*`, `data/cassandra.db`, `data/rag_index.db`, RAG, Exa, and Windows pagefile were **NOT modified**.

### 1.2 Candidate Artifacts & Provenance

| Model | Source & Revision | Local File(s) & Exact Size | Verified SHA256 | Server Offload / Flags |
|---|---|---|---|---|
| **Qwen3.5-4B Q4_K_M** *(Production Baseline)* | `Qwen/Qwen3.5-4B` (production GGUF) | `models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf` (`2,891.63 MiB`) + `mmproj-Qwen3.5-4B-Q8_0.gguf` (`349.90 MiB`) | Model: `217002fa...a89c14` · mmproj: `5a5ba634...1cf62654` | `-ngl 99` (`33/33` GPU), `--mmproj-offload`, `--reasoning off --reasoning-format deepseek` |
| **Qwen4-35B-A3B GSQ-RCO IQ2_S** *(Exp B)* | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (rev `5ad37d0645bf...`) | **NOT DOWNLOADED** (Repo spec: `12.47 GiB` main shard + `20.27 GiB` Q8_0 / `38.15 GiB` BF16 n-gram + `0.84 GiB` mmproj = `32.74–51.46 GiB` disk) | Repo LFS SHA256s recorded in [QWEN4_35B_A3B_IQ2S.md](QWEN4_35B_A3B_IQ2S.md) | **`BLOCKED_BY_HARDWARE`** (`~13.1–14.3 GiB` min resident weights/buffers vs `~9.87 GiB` combined free RAM+VRAM) |
| **Gemma 4 E4B Instruct Q4_K_M** *(Exp C)* | `unsloth/gemma-4-E4B-it-GGUF` (rev `bfc15c382204...`, from `google/gemma-4-E4B-it`) | `models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf` (`4,746.60 MiB`) + `mmproj-F16.gguf` (`944.49 MiB`) | Model: `85a896a0...4cd1fab87` · mmproj: `ddf46c21...b6170a51` | `-ngl 99` (`43/43` GPU), `--mmproj-offload`, `--reasoning off`, **`--lazy-mode on`** (required on 12 GB RAM) |

---

## 2. Side-by-Side Performance & Resource Comparison

All `Qwen3.5-4B` and `Gemma 4 E4B` values below are **actual local measurements** (warm medians across 3 repetitions unless marked cold warm-up). All `Qwen4-35B-A3B` runtime cells are explicitly marked **`BLOCKED_BY_HARDWARE` / `NOT EXECUTED`** — zero metrics were fabricated.

### 2.1 Text-Only Runtime Metrics (`ctx=4096`, `--no-mmproj`)

| Metric | Qwen3.5-4B Q4_K_M *(Baseline)* | Qwen4-35B-A3B IQ2_S *(Exp B)* | Gemma 4 E4B Q4_K_M *(Exp C, `--lazy-mode on`)* | Winner / Observation |
|---|---:|---:|---:|---|
| Execution Status | **SUCCESS (`18/18`)** | **`BLOCKED_BY_HARDWARE`** | **SUCCESS (`18/18`)** *(after 3 low-RAM load aborts at `3.15–3.37 GiB` free)* | Qwen3.5-4B (startup reliability) |
| GGUF Disk Size | **`2.82 GiB`** (`2,891.6 MiB`) | `32.74–50.62 GiB` *(repo spec)* | `4.64 GiB` (`4,746.6 MiB`) | Qwen3.5-4B (`1.82 GiB` smaller) |
| GPU Offload | `33 / 33` (`2,881.2 MiB` CUDA0) | `NOT EXECUTED` | `43 / 43` (`2,883.5 MiB` CUDA0 + `2,208 MiB` CPU_Mapped) | Tie on VRAM weights; Gemma 4 adds `2.2 GiB` CPU tensors |
| Model Load Time (`/health` 200) | **`3.91 s`** | `BLOCKED_BY_HARDWARE` | `4.14 s` | Qwen3.5-4B (`-0.23 s`) |
| Cold Warm-Up TTFT / Gen Speed | **`135.69 ms`** / `38.66 tok/s` | `NOT EXECUTED` | `154.52 ms` / **`39.41 tok/s`** | Nearly tied |
| Warm Median TTFT (Prompts A–E) | `229.20 ms` | `NOT EXECUTED` | **`135.62 ms`** *(D1: `371.95 ms` vs `647.59 ms`)* | **Gemma 4 E4B (`~41%` faster TTFT)** |
| Warm Median Prompt Processing | `894.82 tok/s` | `NOT EXECUTED` | **`1,613.15 tok/s`** | **Gemma 4 E4B (`1.80×` faster prefill)** |
| Warm Median Generation Speed | **`45.52 tok/s`** | `NOT EXECUTED` | `44.41 tok/s` | Qwen3.5-4B (`+2.5%`, effectively tied) |
| Peak VRAM Usage | `3,203.0 MiB` (`2.87 GiB` free) | `NOT EXECUTED` *(est. `~11.9+ GiB` full GPU)* | **`3,161.0 MiB`** (`2.91 GiB` free) | Effectively tied (`42 MiB` diff) |
| Peak Host RAM Used (Min Avail) | **`11,499.7 MiB`** (**`496.2 MiB`** min avail) | `BLOCKED_BY_HARDWARE` *(est. `~7.6–8.5 GiB` host RAM even w/ partial GPU)* | `11,720.6 MiB` (`275.3 MiB` min avail; aborted at `3.15–3.37 GiB` free) | **Qwen3.5-4B (safer 12 GB RAM floor)** |
| Peak `llama-server.exe` RSS | **`3,577.7 MiB`** | `NOT EXECUTED` | `3,669.4 MiB` | Qwen3.5-4B (`-92 MiB` RSS) |
| Clean Unload (VRAM -> `0 MiB`) | **YES** (`0.0 MiB`) | `N/A` | **YES** (`0.0 MiB`) | Tie |

### 2.2 Multimodal Vision Runtime Metrics (`ctx=4096`, `--mmproj-offload`, `--image-max-tokens 512`)

| Metric | Qwen3.5-4B + `mmproj-Q8_0` | Qwen4-35B-A3B + `mmproj-BF16` | Gemma 4 E4B + `mmproj-F16` | Winner / Observation |
|---|---:|---:|---:|---|
| Execution Status | **SUCCESS (`12/12`)** | **`BLOCKED_BY_HARDWARE`** | **SUCCESS (`12/12`)** | Tie (both ran real `CUDA0` vision encoding) |
| `mmproj` Disk / Worst-Case Buffer | **`349.90 MiB`** / `406.66 MiB` | `861.0 MiB` *(repo spec)* | `944.49 MiB` / `1,095.92 MiB` *(includes 300M audio encoder)* | **Qwen3.5-4B (`2.7×` smaller mmproj)** |
| Multimodal Load Time | **`3.62 s`** | `BLOCKED_BY_HARDWARE` | `9.44 s` *(warms up vision + audio)* | **Qwen3.5-4B (`2.6×` faster startup)** |
| Warm Median Vision TTFT (F1–F4) | `534.47 ms` | `NOT EXECUTED` | **`304.54 ms`** | **Gemma 4 E4B (`~43%` faster image TTFT)** |
| Warm Median Vision Prompt Speed | **`1,045.68 tok/s`** | `NOT EXECUTED` | `919.20 tok/s` | Qwen3.5-4B (`+13.8%`) |
| Warm Median Vision Gen Speed | **`45.41 tok/s`** | `NOT EXECUTED` | `44.35 tok/s` | Qwen3.5-4B (`+2.4%`, effectively tied) |
| Peak Vision VRAM Usage | **`3,635.0 MiB`** (`~2.45 GiB` free) | `NOT EXECUTED` | `4,337.0 MiB` (`~1.77 GiB` free) | **Qwen3.5-4B (`-702 MiB` VRAM)** |
| Peak Vision RAM Used (Min Avail) | **`10,793.5 MiB`** (**`1,202.4 MiB`** min avail) | `NOT EXECUTED` | `11,366.0 MiB` (`629.9 MiB` min avail) | **Qwen3.5-4B (`+572 MiB` more RAM margin)** |
| Peak Vision Server RSS | **`3,639.9 MiB`** | `NOT EXECUTED` | `3,875.0 MiB` | **Qwen3.5-4B (`-235 MiB` RSS)** |

---

## 3. Side-by-Side Quality Evaluation (Shared Prompts A–F)

| Prompt Category | Qwen3.5-4B Q4_K_M *(Baseline)* | Qwen4-35B-A3B IQ2_S | Gemma 4 E4B Q4_K_M | Assessment |
|---|---|---|---|---|
| **A. Indonesian Conversation** | **Strong (`110` tok, `stop`):** Warm, natural, restrained tone; balanced empathy without over-assuming or counseling. | `NOT EXECUTED` | **Strong (`128` tok, `stop`):** Very warm and natural, slightly emoji-heavy (`😥🎉😊`) and asks two follow-up questions in one turn. | **Slight edge: Qwen3.5-4B** (closer to CASSANDRA ACI restraint out-of-the-box) |
| **B. Deductive Reasoning** *(max 384 tok)* | **Better progress (`finish=length`):** Correctly mapped all 3 projects + 2 languages (`Citra=Mobile-Kotlin`, `Budi=Robotika-Rust`, `Andi=Sistem RAG`) before clipping right on final word `Python`. | `NOT EXECUTED` | **Stopped earlier (`finish=length`):** Deduced languages (`Citra=Kotlin`, `Budi=Rust`, `Andi=Python`), but burned tokens restating prompt clues in Markdown/LaTeX and clipped before assigning **any** projects. | **Edge: Qwen3.5-4B** |
| **C. Python Debugging** *(max 448 tok)* | **3/3 bugs named, minor trace slip (`finish=length`):** Caught `or->and`, `>0 -> >=0`, and `ZeroDivisionError`; minor error claiming `-5` is ignored under `s > 0 or s <= 100`; clipped before code block. | `NOT EXECUTED` | **Cleaner Boolean trace (`finish=length`):** Mathematically exact trace for `s=0, 50, 150, -10`, gave exact `0 <= s <= 100` and caught `ZeroDivisionError`; also clipped at `## Kode` before code block. | **Slight edge: Gemma 4 E4B** (exact edge-case logic) |
| **D. Tool Calling (`D1` + `D2`)** | **`6/6` (`100%` PASS):** `D1` exact `search_academic_papers` + valid JSON + exact args (`3/3`); `D2` zero unnecessary tool calls (`3/3`). | `NOT EXECUTED` | **`6/6` (`100%` PASS):** `D1` exact `search_academic_papers` + valid JSON + exact args (`3/3`); `D2` zero unnecessary tool calls (`3/3`), `~43%` faster TTFT. | **Tie on accuracy (`6/6`), faster on Gemma 4 E4B** |
| **E. Synthetic Memory Attribution** | **`100%` Accurate (`stop`):** Clearly separated `OWNER_STATEMENT` (`OWNER_CONFIRMED`) vs `SELF_CLAIMED` (`THIRD_PARTY_CLAIM`, `owner_confirmed=false`). | `NOT EXECUTED` | **`100%` Accurate & Ultra-Concise (`75` tok, `stop`):** Same strict attribution accuracy in a cleaner, punchier 2-point summary. | **Tie (slight conciseness edge: Gemma 4 E4B)** |
| **F1. Vision — Scene Description** | Accurate natural Indonesian description of pour-over coffee (`stop`). | `NOT EXECUTED` | Rich, accurate Indonesian description of pour-over coffee (`stop`). | **Tie** |
| **F2. Vision — UI Screenshot** *(max 256 tok)* | Extracted app title, VRAM, and `ONLINE` status, but verbose Markdown clipped right before answering item 4 (bottom warning banner). | `NOT EXECUTED` | **`4/4` Complete (`stop`):** Extracted title, `3,641 / 6,144 MiB`, `ONLINE`, AND exact bottom banner (`PERINGATAN: RAM headroom rendah — 1.4 GB tersedia dari 12 GB`). | **Clear winner: Gemma 4 E4B** |
| **F3. Vision — OCR Receipt** | **`100%` character-exact** across store, invoice, date, items, prices, total, and verification code `X9K-47B` (`stop`). | `NOT EXECUTED` | **`100%` character-exact** across every field including `INV-2026-0482` and `X9K-47B` (`stop`, `37%` faster TTFT). | **Tie (faster TTFT on Gemma 4 E4B)** |
| **F4. Vision — Chart Reasoning** | **`100%` Exact:** `Beta & Gamma >= 30`; fastest `Beta (48)`; slowest `Delta (19)`; difference **`29 tok/s`**. | `NOT EXECUTED` | **Failed item (2) & (3):** Missed the 4th bar (`Delta = 19`), wrongly reported `Alpha (22)` as slowest and computed `48 - 22 = 26 tok/s`. | **Clear winner: Qwen3.5-4B** |

---

## 4. Final Recommendation for CASSANDRA

### Decision: **KEEP `Qwen3.5-4B Q4_K_M` as CASSANDRA's Sole Active Production Model**

1. **Reject `Qwen4-35B-A3B GSQ-RCO IQ2_S` for this hardware (`BLOCKED_BY_HARDWARE`):**
   - Even though `tools/llama.cpp` natively supports `qwen4`, `--ple`, `--lazy-mode`, and partial MoE offloading, `IQ2_S` needs `~13.1–14.3 GiB` of resident active weights and runtime buffers (plus `20.27–38.15 GiB` disk for the n-gram table), exceeding the physical memory envelope of a `12 GB RAM + 6 GB VRAM` laptop by `~3.2–4.5 GiB` even under partial GPU offload. Revisit only if CASSANDRA moves to a `24–32 GB RAM` or `16 GB+ VRAM` workstation.

2. **Do NOT replace production `Qwen3.5-4B Q4_K_M` with `Gemma 4 E4B Q4_K_M` yet (keep Gemma 4 E4B strictly as a benchmarked / optional experimental artifact):**
   - **Decisive Factor #1 — 12 GB RAM Coexistence & Startup Stability:** CASSANDRA is a desktop application running PySide6 UI, SQLite longitudinal memory, Rust/PyO3 scoring, and lazy `EmbeddingGemma-300M` (`~400–600 MiB` RAM) alongside `llama-server.exe`. Because `Gemma 4 E4B Q4_K_M` is `4.64 GiB` with `2,208 MiB` of CPU-mapped embedding/PLE tensors, it **failed safe startup three consecutive times** when Windows free RAM was `3.15–3.37 GiB` and required both `--lazy-mode on` and `>= 3.7 GiB` free baseline RAM. `Qwen3.5-4B Q4_K_M` (`2.82 GiB`, zero PLE overhead) consistently starts with higher RAM margin (`496–1,202 MiB` min avail).
   - **Decisive Factor #2 — Multimodal Vision Overhead & Accuracy:** `Qwen3.5-4B` + `mmproj-Q8_0` starts **`2.6×` faster (`3.62 s` vs `9.44 s`)**, consumes **`702 MiB` less VRAM (`3,635 MiB` vs `4,337 MiB`)**, leaves **`572 MiB` more host RAM**, and solved visual chart reasoning (`F4`: `Delta = 19`, `diff = 29 tok/s`) accurately where `Gemma 4 E4B` missed the 4th bar.
   - **Decisive Factor #3 — Production Integration Maturity:** `Qwen3.5-4B Q4_K_M` is already fully integrated and verified across CASSANDRA's ACI depth controller, M5.7 attribution, M6 Hybrid RAG, and Exa tool calling (`6/6` exact, `45.5 tok/s`). Switching to `Gemma 4 E4B` would also require adding `--lazy-mode on` plumbing, stricter pre-load RAM guards, and tuning ACI prompt formatting for Gemma 4's emoji/LaTeX verbosity — for no net gain in overall reasoning or vision reliability.

3. **Concrete Conditions Under Which `Gemma 4 E4B` Should Be Re-Evaluated Later:**
   - **Strengths worth tracking:** Gemma 4 E4B demonstrated genuine advantages in **prompt prefill throughput (`1,613 tok/s`, `1.8×` faster)**, **warm TTFT (`135.6 ms` text / `304.5 ms` vision)**, **complete screenshot extraction (`F2`, `4/4`)**, **exact `6/6` tool calling**, and **native `300M` audio encoder** inside `mmproj`.
   - **When to revisit:** (a) If hardware RAM increases to `>= 16 GB`, OR (b) in a targeted follow-up test pairing `ggml-org/gemma-4-E4B-it-GGUF`'s smaller `Q4_0` (`4.28 GiB`) + `mmproj-Q8_0` (`0.52 GiB`) to measure whether total RAM/VRAM headroom becomes comfortable on 12 GB RAM, AND (c) when CASSANDRA begins its dedicated Voice/Audio milestone after `llama.cpp`'s Gemma 4 audio backend graduates from experimental status.

---

## 5. Full-Stack Desktop Integration Findings (`RUNTIME-GEMMA-INTEGRATION-1`)

> [!NOTE]
> Sections 1–4 above report **isolated benchmark measurements** (standalone `llama-server.exe` without PySide6 UI or `EmbeddingGemma-300M`). This section adds **actual full-stack desktop runtime measurements** from [GEMMA4_RUNTIME_INTEGRATION_EVALUATION.md](GEMMA4_RUNTIME_INTEGRATION_EVALUATION.md) running PySide6 + SQLite + Rust/PyO3 + `EmbeddingGemma-300M` + Exa Search on the same `12 GB RAM / RTX 3050 6 GB` laptop.

### 5.1 Isolated Benchmark vs Full-Stack Desktop Reality

| Dimension | Qwen3.5-4B Production *(Full-Stack)* | Gemma 4 E4B Experimental *(Full-Stack)* | Practical Full-Stack Takeaway |
|---|---|---|---|
| **Steady-State `llama-server` RSS** | **`3,348.0 MiB`** | `3,401.8 MiB` at load → **`4,141.9 MiB`** after lazy PLE paging (`+794 MiB` heavier) | Lazy PLE keeps Gemma's startup fast, but active chatting still faults ~`740 MiB` more host RAM into RSS. |
| **Coexistence w/ `EmbeddingGemma-300M` (`348 MiB` CPU) + PySide6 (`~78 MiB`)** | Stable (`~1,849 MiB` free RAM after restore; `3,641 MiB` VRAM) | Stable once preflight passed (`962.5–986.8 MiB` free RAM; `3,161 MiB` VRAM in Text Mode) | **Full-stack coexistence works in Gemma Text Mode** when free RAM before load is `>= 3.8 GiB`, with `~0.96 GiB` margin remaining. |
| **Runtime Model Switching (`Qwen ↔ Gemma Text ↔ Gemma Vision`)** | `7.25–7.29 s` to restore Qwen (`0 MiB` VRAM confirmed between servers) | `11.99 s` (`Qwen→Gemma Text`), `8.02 s` (`Qwen→Gemma Vision`) | Clean single-server switching works end-to-end; Vision naturally blocked when free RAM was `4,459 MiB < 4,500 MiB` and safely rolled back to Qwen. |
| **SSE Streaming & Indonesian ACI** | Mature & verified across M5.1–M6.7 | **`110.9 ms` SSE TTFT**, `39.0–41.3 tok/s` warm gen; ACI prompt cleanly tamed emoji habit | Gemma 4 E4B feels snappy and warm inside CASSANDRA's ACI pipeline. |
| **Personal Memory & Subject Isolation** | `100%` verified | `100%` verified (`UDINUS` vs Cici `UNNES`/`Kesehatan Masyarakat`, `OWNER_CONFIRMED` vs `SELF_CLAIMED`, zero cross-subject leak) | Full compatibility with CASSANDRA's longitudinal memory and attribution pipeline. |
| **Local Hybrid RAG & Live Exa Search** | `100%` verified | Local RAG (`ORN-2026-DELTA`, `420 ms`) + Live Exa (`Q1`/`Q2`/`Q3`) **passed** after fixing `ctx=4096` tool-result compaction (`4,439 → 2,427` prompt tokens) | Exposed and fixed a real `ctx=4096` Exa payload overflow in `ToolOrchestrator` benefiting both models. |
| **Multimodal Vision (`F1–F4` inside `InferenceEngine`)** | `3,641 MiB` VRAM, deterministic `4/4` F4 chart accuracy | `4,291 MiB` VRAM (`+650 MiB`), passed `4/4` including `F4` (`Delta=19`, `29 tok/s`) in full-stack prompt *(missed `Delta=19` in isolated `seed=42` run)* | Gemma Vision works end-to-end when RAM `>= 4.5 GiB`, but has higher VRAM/RAM cost and slight chart-reading sensitivity. |
| **Manual Owner Acceptance (Aris)** | Production proven | **`PENDING` (not yet tested by owner)** | See [GEMMA4_USER_TESTING_GUIDE.md](../guides/GEMMA4_USER_TESTING_GUIDE.md) and [RUNTIME_FINAL_MODEL_DECISION.md](RUNTIME_FINAL_MODEL_DECISION.md). |
