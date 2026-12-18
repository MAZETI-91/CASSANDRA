# Experiment A — Qwen3.5-4B Q4_K_M Production Baseline Report

**Benchmark Series:** Runtime Model Benchmark (Qwen3.5-4B vs Qwen4-35B-A3B vs Gemma 4 E4B)  
**Branch:** `feature/qwen35-runtime`  
**Date (UTC):** `2026-12-14T17:43Z`  
**Status:** **COMPLETED & STABLE** (Production baseline preserved untouched)

---

## 1. Environment, Artifacts & Runtime Configuration

- **Hardware:** Intel 14-core / 20-thread (`Intel64 Family 6 Model 183 Stepping 1`), RAM `11.71 GiB` (`11,996 MiB` usable), NVIDIA GeForce RTX 3050 6 GB Laptop GPU (`6,144 MiB` VRAM, Driver `581.86`), Disk `D:` `96.18 GB` free.
- **Runtime:** `tools/llama.cpp/llama-server.exe` — `version: 1.1.0-dev (build 1, commit 59b716523) | built with Clang 18.1.8 for Windows AMD64` (CUDA 12 backend via `ggml-cuda.dll`).
- **Model Artifact:**
  - Path: `models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf`
  - Size: `3,032,091,584 bytes` (`2,891.63 MiB`)
  - SHA256: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`
- **Multimodal Projector Artifact:**
  - Path: `models/gguf/qwen35-4b/mmproj-Qwen3.5-4B-Q8_0.gguf`
  - Size: `366,894,560 bytes` (`349.90 MiB`)
  - SHA256: `5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654`
- **Server Parameters (Shared Baseline):**
  - `ctx_size = 4096`, `batch_size = 512`, `ubatch_size = 256`, `parallel_slots = 1`, `n_gpu_layers = 99` (`33/33` layers offloaded to `CUDA0`), `--jinja`, `--reasoning off`, `--reasoning-format deepseek`, `-fa auto`, `-cram 512`, `--no-webui`.
  - Multimodal pass: `-mm mmproj-Qwen3.5-4B-Q8_0.gguf --mmproj-offload --image-max-tokens 512` (worst-case `mmproj` buffer `406.66 MiB`).
  - Generation settings: `temperature = 0.2`, `top_p = 0.9`, `seed = 42`, `stream = true`, `cache_prompt = false`.
- **Measurement Tools:** `psutil` (Windows system RAM + `llama-server.exe` RSS + CPU%), `nvidia-smi` (VRAM total/used/free + GPU utilization%), 120 ms background sampler for prompt vs generation phases, SSE streaming wall-clock TTFT, and `llama.cpp` server `timings`.
- **Reproducible Harness:** `scripts/benchmarks/runtime_model_benchmark.py`.

---

## 2. Performance Measurements (Cold-Start Warm-Up + 3 Measured Repetitions)

### 2.1 High-Level Summary

| Metric | Text-Only (`--no-mmproj`) | Multimodal Vision (`--mmproj-offload`) |
|---|---:|---:|
| GPU Layers Offloaded | `33 / 33` (`CUDA0 = 2,881.17 MiB`) | `33 / 33` + `mmproj` (`+406.66 MiB`) |
| KV + Recurrent Buffers | `128.00 MiB` KV + `50.25 MiB` RS | `128.00 MiB` KV + `50.25 MiB` RS |
| Model Load Time (until `/health` 200) | **`3.91 s`** | **`3.62 s`** |
| Cold Warm-Up TTFT / Gen Speed | `135.69 ms` / `38.66 tok/s` | `99.25 ms` / `37.98 tok/s` |
| Warm Median TTFT | **`229.20 ms`** (prompts A–E) | **`534.47 ms`** (vision F1–F4) |
| Warm Median Prompt Processing Speed | **`894.82 tok/s`** | **`1,045.68 tok/s`** |
| Warm Median Generation Speed | **`45.52 tok/s`** | **`45.41 tok/s`** |
| Peak VRAM Usage | **`3,203.0 MiB`** / `6,144 MiB` | **`3,635.0 MiB`** / `6,144 MiB` |
| Peak System RAM Used (Min Available) | `11,499.7 MiB` (`496.2 MiB` min avail) | `10,793.5 MiB` (`1,202.4 MiB` min avail) |
| Peak `llama-server.exe` RSS | `3,577.7 MiB` | `3,639.9 MiB` |
| Stability / Crashes | `18/18` requests succeeded (`0` errors) | `12/12` vision requests succeeded (`0` errors) |

### 2.2 Per-Prompt Individual & Median Results

| Prompt ID | Rep 1 / 2 / 3 TTFT (ms) | Median TTFT | Median Prompt (tok/s) | Median Gen (tok/s) | Finish Reason |
|---|---:|---:|---:|---:|---|
| `A_indonesian_conversation` | `230.6 / 246.2 / 198.5` | `230.57 ms` | `458.69` | `44.92` | `stop` |
| `B_reasoning_logic` | `273.8 / 247.3 / 217.1` | `247.34 ms` | `856.13` | `45.53` | `length` (`384` tok) |
| `C_coding_debug` | `209.6 / 225.0 / 192.4` | `209.64 ms` | `895.87` | `45.57` | `length` (`448` tok) |
| `D1_tool_call_positive` | `680.3 / 647.5 / 647.6` | `647.59 ms` | `1,479.51` | `45.19` | `tool_calls` |
| `D2_tool_call_negative` | `430.7 / 429.5 / 417.9` | `429.50 ms` | `1,533.27` | `45.30` | `stop` |
| `E_personal_memory_attribution` | `234.3 / 231.7 / 227.8` | `231.71 ms` | `1,059.01` | `45.51` | `stop` |
| `F1_image_description` (`1024x1024`) | `1,293.7 / 575.8 / 579.1` | `579.13 ms` | `1,021.91` | `45.27` | `stop` |
| `F2_screenshot_understanding` (`960x540`) | `601.1 / 556.9 / 549.3` | `556.90 ms` | `1,072.44` | `45.37` | `length` (`256` tok) |
| `F3_ocr_text_extraction` (`720x520`) | `466.2 / 422.3 / 429.9` | `429.92 ms` | `1,001.25` | `45.51` | `stop` |
| `F4_visual_reasoning` (`840x520`) | `519.7 / 481.5 / 467.6` | `481.47 ms` | `1,084.80` | `45.47` | `length` (`256` tok) |

### 2.3 Five-Point Memory Timeline (Representative Text & Vision Runs)

| Measurement Point | Text-Only (`B_reasoning_logic`) | Multimodal Vision (`F4_visual_reasoning`) |
|---|---|---|
| 1. Before model loading | RAM used `8,255.7 MiB` (`3,740.2 MiB` avail), VRAM `0.0 MiB` | RAM used `7,384.3 MiB` (`4,611.6 MiB` avail), VRAM `0.0 MiB` |
| 2. Immediately after loading | RAM used `11,322.7 MiB` (`673.2 MiB` avail), RSS `3,331.3 MiB`, VRAM `3,199.0 MiB` | RAM used `10,576.4 MiB` (`1,419.5 MiB` avail), RSS `3,336.1 MiB`, VRAM `3,601.0 MiB` |
| 3. During prompt processing | Peak RAM `11,097.1 MiB`, RSS `3,109.6 MiB`, VRAM `3,201.0 MiB`, GPU `93%` | Peak RAM `10,628.9 MiB`, RSS `3,635.6 MiB`, VRAM `3,635.0 MiB`, GPU `97%` |
| 4. During generation | Peak RAM `11,160.8 MiB`, RSS `3,168.6 MiB`, VRAM `3,203.0 MiB`, GPU `96%`, CPU `85.2%` | Peak RAM `10,705.1 MiB`, RSS `3,638.7 MiB`, VRAM `3,635.0 MiB`, GPU `97%`, CPU `27.1%` |
| 5. After generation / After unload | After gen: VRAM `3,203.0 MiB`, RAM avail `939.0 MiB` · After unload: VRAM **`0.0 MiB`**, RAM avail `4,599.3 MiB` | After gen: VRAM `3,635.0 MiB`, RAM avail `1,307.3 MiB` · After unload: VRAM **`0.0 MiB`**, RAM avail `5,145.1 MiB` |

---

## 3. Quality Evaluation (Actual Outputs & Honest Limitations)

- **A. Indonesian Conversation (Strong):** Warm, natural, and encouraging Indonesian response (`110` tokens, `finish=stop`) acknowledging both fatigue and joy of fixing a bug without over-assuming or counseling.
- **B. Reasoning (Mostly Correct, Verbose Truncation):** Derived steps 1–4 accurately (`Citra = Aplikasi Mobile - Kotlin`, `Budi = Robotika - Rust`, `Andi = Sistem RAG`), but verbose Markdown bulleting caused it to hit `max_tokens=384` (`finish=length`) just before completing the final summary line (`Python` for Andi).
- **C. Coding Debug (3/3 Bugs Identified, Verbose Truncation & Minor Logic Slip):** Correctly identified all three bugs (`or` -> `and`, `s > 0` -> `s >= 0`, `ZeroDivisionError` when `count == 0`). Two honest limitations observed: (1) slightly misstated the negative-number trace under `s > 0 or s <= 100` (wrote `-5` would be ignored when `-5 <= 100` evaluates to `True`), and (2) verbose Markdown caused `finish=length` at `448` tokens before emitting the corrected code block.
- **D. Tool Calling (6/6 — `100%` Exact):**
  - `D1` (`3/3` PASS): Selected `search_academic_papers`, valid JSON, exact arguments `{"query": "Reciprocal Rank Fusion", "max_results": 5, "year_from": 2024}`.
  - `D2` (`3/3` PASS): Zero unnecessary tool calls; answered list vs tuple directly in 2 concise Indonesian sentences.
- **E. Synthetic Personal Memory Attribution (100% Accurate):** Correctly stated Cici's Public Health major comes from `OWNER_STATEMENT` (`OWNER_CONFIRMED`) and explicitly refused to treat Cici's sibling claim as confirmed (`SELF_CLAIMED`, `THIRD_PARTY_CLAIM`, `owner_confirmed=false`).
- **F. Vision (Strong OCR & Chart Reasoning; Slight Verbosity on `max_tokens=256`):**
  - `F1` (Scene description): Accurate natural Indonesian description of pour-over coffee (`finish=stop`).
  - `F2` (Screenshot): Correctly extracted `Cassandra Runtime Monitor`, `llama.cpp CUDA`, `3,641 / 6,144 MiB` (`Free: 2,503 MiB`), and `ONLINE`, but verbose Markdown headings hit `256` tokens right at the start of section 4 (bottom warning banner).
  - `F3` (OCR): **100% character-exact** across every field (`TOKO TEKNOLOGI NUSANTARA`, `INV-2026-0482`, `14 Desember 2026`, `Kabel USB-C 2m Rp 85.000`, `Stand Laptop Aluminium Rp 195.000`, `Rp 280.000`, `X9K-47B`).
  - `F4` (Visual reasoning): **100% exact** (`Beta` & `Gamma` meet `30 tok/s`; fastest = `Beta 48`; slowest = `Delta 19`; difference = `48 - 19 = 29 tok/s`).

---

## 4. Baseline Verdict

`Qwen3.5-4B Q4_K_M` runs with **rock-solid stability**, **`~45.5 tok/s`** generation speed, **100% tool-calling reliability**, **100% OCR/visual-reasoning accuracy**, and **~2.4–2.8 GiB free VRAM headroom** on the RTX 3050 6 GB. Its primary observed weakness under raw prompts (without CASSANDRA's ACI conciseness prompt) is verbose Markdown formatting that can clip long reasoning/coding replies under tight `max_tokens` caps, and a tight Windows system RAM floor (`~496 MiB` min avail during text-only load when OS baseline usage was `8.25 GiB`).
