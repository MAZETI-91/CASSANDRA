# Experiment C — Gemma 4 E4B Instruct Q4_K_M Evaluation Report

**Benchmark Series:** Runtime Model Benchmark (Qwen3.5-4B vs Qwen4-35B-A3B vs Gemma 4 E4B)  
**Branch:** `feature/qwen35-runtime`  
**Date (UTC):** `2026-12-14T18:41Z`  
**Status:** **COMPLETED** (Text-only `18/18` + Multimodal Vision `12/12` passed with `--lazy-mode on`; important 12 GB Windows host RAM load-floor caveat documented below)

---

## 1. Environment, Artifacts & Runtime Configuration

- **Hardware:** Intel 14-core / 20-thread (`13th Gen Intel(R) Core(TM) i7-13650HX`), RAM `11.71 GiB` (`11,995.9 MiB` usable), NVIDIA GeForce RTX 3050 6 GB Laptop GPU (`6,144 MiB` VRAM, Driver `581.86`).
- **Runtime:** `tools/llama.cpp/llama-server.exe` — `version: 1.1.0-dev (build 1, commit 59b716523) | built with Clang 18.1.8 for Windows AMD64` (CUDA 12 backend via `ggml-cuda.dll`, multimodal via `libmtmd.dll`). No runtime binary upgrade was required.
- **Model Source & Revision:**
  - Repository: `unsloth/gemma-4-E4B-it-GGUF` (Apache 2.0, ungated; derived from `google/gemma-4-E4B-it`, chosen because `ggml-org/gemma-4-E4B-it-GGUF` publishes only `Q4_0`/`Q8_0`/`BF16` and does not publish `Q4_K_M`).
  - Exact HuggingFace Revision: `bfc15c382204943c3a8fff0c750b94ae2364d7a3`.
  - Architecture: `gemma4` (`E4B`, `7.52B` total parameters = `~4.5B` effective + `~3.0B` Per-Layer Embeddings + token embeddings, 42 layers, hybrid 512-token sliding window + global attention with shared KV layers, 262,144 vocab, 131,072 native context).
- **Verified Local Artifacts (`models/gguf/gemma4-e4b/`, isolated from production):**
  - Model GGUF: `models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf`
    - Exact size: `4,977,171,584 bytes` (`4,746.60 MiB` / `4.64 GiB`, `5.28 BPW`)
    - Verified SHA256: `85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87` (**MATCH**)
  - Multimodal Projector GGUF: `models/gguf/gemma4-e4b/mmproj-F16.gguf`
    - Exact size: `990,372,672 bytes` (`944.49 MiB` / `0.92 GiB`, 1,411 tensors: includes both `~150M` vision encoder and `~300M` audio encoder)
    - Verified SHA256: `ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51` (**MATCH**)
- **Server Parameters (Matched Shared Baseline + Required Lazy-PLE Flag):**
  - `ctx_size = 4096`, `batch_size = 512`, `ubatch_size = 256`, `parallel_slots = 1`, `n_gpu_layers = 99` (`43/43` layers offloaded to `CUDA0`), `--jinja`, `--reasoning off`, `-fa auto`, `-cram 512`, `--no-webui`, **`--lazy-mode on`** (see Section 2 for why this flag and baseline RAM headroom mattered).
  - Multimodal Vision pass: `-mm mmproj-F16.gguf --mmproj-offload --image-max-tokens 512` (estimated worst-case `mmproj` buffer `1,095.92 MiB`, `CUDA0` compute buffer `143.65 MiB`).
  - Generation settings (identical to Experiment A): `temperature = 0.2`, `top_p = 0.9`, `seed = 42`, `stream = true`, `cache_prompt = false`.
- **Reproducible Harness:** `scripts/benchmarks/runtime_model_benchmark.py` (text-only run first, multimodal vision run second).

---

## 2. Host RAM Load-Safety Audit (12 GB Windows 11 Finding)

Because `Gemma 4 E4B Q4_K_M` is `4.64 GiB` on disk (`7.52B` total parameters including **`1,848.00 MiB`** Per-Layer Embeddings `per_layer_token_embd.weight` + **`360.00 MiB`** `token_embd.weight` = **`2,208.00 MiB`** CPU-mapped tensors, alongside **`2,883.51 MiB`** GPU layers on `CUDA0`), **startup RAM headroom on a 12 GB Windows laptop proved significantly tighter than `Qwen3.5-4B` (`2.82 GiB` file size)**:

| Load Attempt | Baseline Free RAM Before Load | Flags Tested | Result | Actual Observed Behavior |
|---|---:|---|---|---|
| Attempt 1 | `3,153.7 MiB` | Default (`--load-mode auto`, `--lazy-mode auto`) | **ABORTED by RAM guard** | Available RAM dipped to **`172 MiB`** (`< 180 MiB` floor) during `mmap` tensor upload (`--lazy-mode auto` only triggers above `4 GiB`, leaving the `1,848 MiB` PLE tensor non-lazy) |
| Attempt 2 | `3,223.3 MiB` | `--lazy-mode on` (with `mmap`) | **ABORTED by RAM guard** | Enabled lazy read on `per_layer_token_embd.weight`, but transient `mmap` upload of `2,883.51 MiB` GPU weights still dipped available RAM to **`158 MiB`** while baseline free RAM was only `3.15 GiB` |
| Attempt 3 | `3,373.2 MiB` | `--load-mode none` (no `mmap`) | **ABORTED by RAM guard** | `llama.cpp` allocated **`2,208.00 MiB` pinned `CUDA_Host` RAM**, dropping available RAM to **`6 MiB`** (unsafe on 12 GB host) |
| **Attempt 4 (Measured Text-Only)** | **`3,725.1 MiB`** | **`--lazy-mode on` (default `mmap`)** | **SUCCESS (`18/18` OK)** | Loaded in `4.14 s`; `405.5 MiB` avail right after load, `275.3 MiB` min avail during Prompt A, settling to `1,002–1,131 MiB` avail during B–E |
| **Attempt 5 (Measured Vision)** | **`4,366.2 MiB`** | **`--lazy-mode on --mmproj-offload`** | **SUCCESS (`12/12` OK)** | Loaded in `9.44 s`; `981.5 MiB` avail right after load, `629.9 MiB` min avail during F1, settling to `935–1,063 MiB` avail during F2–F4 |

**Practical Takeaway:** On a 12 GB RAM Windows laptop, `Gemma 4 E4B Q4_K_M` requires **`>= 3.7 GiB` free system RAM before launch** and **`--lazy-mode on`** to load safely without tripping low-RAM guards or triggering OS paging. When Windows + user apps leave only `~3.1–3.2 GiB` free, `Gemma 4 E4B` fails safe startup where `Qwen3.5-4B` (`2.82 GiB`) still has margin.

---

## 3. Performance Measurements (Cold-Start Warm-Up + 3 Measured Repetitions)

### 3.1 High-Level Summary

| Metric | Text-Only (`--no-mmproj`, `--lazy-mode on`) | Multimodal Vision (`mmproj-F16`, `--mmproj-offload`) |
|---|---:|---:|
| GPU Layers Offloaded | `43 / 43` (`CUDA0 = 2,883.51 MiB`) | `43 / 43` + `mmproj` (`+1,095.92 MiB` worst-case) |
| Host Mapped Model Buffers | `CPU_Mapped = 360.00 MiB` + `1,848.00 MiB` PLE (lazy) | `CPU_Mapped = 360.00 MiB` + `1,848.00 MiB` PLE (lazy) |
| KV Cache Buffers (`ctx=4096`) | `64.00 MiB` + `30.00 MiB` (`94.00 MiB` total — SWA + shared KV) | `64.00 MiB` + `30.00 MiB` (`94.00 MiB` total) |
| Model Load Time (until `/health` 200) | **`4.14 s`** | **`9.44 s`** (includes vision + audio dummy warm-up) |
| Cold Warm-Up TTFT / Gen Speed | `154.52 ms` / `39.41 tok/s` | `145.27 ms` / `38.32 tok/s` |
| Warm Median TTFT | **`135.62 ms`** (prompts A–E; D1 `371.95 ms`) | **`304.54 ms`** (vision F1–F4) |
| Warm Median Prompt Processing Speed | **`1,613.15 tok/s`** | **`919.20 tok/s`** |
| Warm Median Generation Speed | **`44.41 tok/s`** | **`44.35 tok/s`** |
| Peak VRAM Usage | **`3,161.0 MiB`** / `6,144 MiB` (`~2.91 GiB` free) | **`4,337.0 MiB`** / `6,144 MiB` (`~1.77 GiB` free) |
| Peak System RAM Used (Min Available) | `11,720.6 MiB` (`275.3 MiB` min avail) | `11,366.0 MiB` (`629.9 MiB` min avail) |
| Peak `llama-server.exe` RSS | `3,669.4 MiB` | `3,875.0 MiB` |
| Stability / Crashes | `18/18` requests succeeded (`0` errors) | `12/12` vision requests succeeded (`0` errors) |

### 3.2 Per-Prompt Individual & Median Results

| Prompt ID | Rep 1 / 2 / 3 TTFT (ms) | Median TTFT | Median Prompt (tok/s) | Median Gen (tok/s) | Finish Reason |
|---|---:|---:|---:|---:|---|
| `A_indonesian_conversation` | `490.8 / 90.6 / 101.8` | `101.84 ms` | `967.56` | `44.45` | `stop` (`128` tok) |
| `B_reasoning_logic` | `140.4 / 144.0 / 129.1` | `140.35 ms` | `1,579.96` | `44.57` | `length` (`384` tok) |
| `C_coding_debug` | `143.6 / 144.5 / 105.5` | `143.63 ms` | `1,681.69` | `44.47` | `length` (`448` tok) |
| `D1_tool_call_positive` | `425.0 / 360.3 / 372.0` | `371.95 ms` | `1,970.28` | `44.13` | `tool_calls` |
| `D2_tool_call_negative` | `198.6 / 194.1 / 226.2` | `198.61 ms` | `1,964.54` | `44.42` | `stop` |
| `E_personal_memory_attribution` | `154.3 / 126.1 / 130.9` | `130.88 ms` | `1,861.40` | `44.29` | `stop` (`75` tok) |
| `F1_image_description` (`1024x1024`) | `1,140.9 / 619.8 / 593.9` | `619.84 ms` | `907.05` | `43.90` | `stop` (`441` img tok) |
| `F2_screenshot_understanding` (`960x540`) | `343.0 / 311.3 / 306.1` | `311.28 ms` | `931.35` | `44.43` | `stop` |
| `F3_ocr_text_extraction` (`720x520`) | `287.0 / 268.6 / 254.7` | `268.63 ms` | `870.41` | `44.53` | `stop` |
| `F4_visual_reasoning` (`840x520`) | `302.2 / 296.6 / 303.0` | `302.23 ms` | `976.06` | `44.43` | `length` (`256` tok) |

*(Note: Prompt `A` Rep 1 and `F1` Rep 1 show higher first-request TTFT (`490.8 ms` / `1,140.9 ms`) due to initial on-demand lazy page faults on `per_layer_token_embd.weight` and first real image graph execution; warm reps 2–3 drop sharply to `90–102 ms` and `594–620 ms`.)*

### 3.3 Five-Point Memory Timeline (Representative Text & Vision Runs)

| Measurement Point | Text-Only (`A_indonesian_conversation` / `B_reasoning_logic`) | Multimodal Vision (`F2_screenshot_understanding` / `F1_image_description`) |
|---|---|---|
| 1. Before model loading | RAM used `8,270.7 MiB` (`3,725.1 MiB` avail), VRAM `0.0 MiB` | RAM used `7,629.7 MiB` (`4,366.2 MiB` avail), VRAM `0.0 MiB` |
| 2. Immediately after loading | RAM used `11,590.3 MiB` (`405.5 MiB` avail), RSS `3,400.8 MiB`, VRAM `3,139.0 MiB` | RAM used `11,014.4 MiB` (`981.5 MiB` avail), RSS `3,409.9 MiB`, VRAM `4,231.0 MiB` |
| 3. During prompt processing | Peak RAM `11,581.2 MiB` (`414.6` avail, A) / `10,885.1 MiB` (`1,110.7` avail, B), VRAM `3,159.0 MiB`, GPU `95%` | Peak RAM `11,267.3 MiB` (`728.5` avail, F1) / `10,953.8 MiB` (`1,042.1` avail, F2), VRAM `4,337.0 MiB`, GPU `95%` |
| 4. During generation | Peak RAM `11,720.6 MiB` (`275.3` avail, A) / `10,911.6 MiB` (`1,084.3` avail, B), VRAM `3,159.0 MiB`, GPU `96%`, CPU `100%` (peak) | Peak RAM `11,366.0 MiB` (`629.9` avail, F1) / `10,977.1 MiB` (`1,018.7` avail, F2), VRAM `4,337.0 MiB`, GPU `96%`, CPU `52.5%` |
| 5. After generation / After unload | After gen (B): VRAM `3,159.0 MiB`, RAM avail `1,127.6 MiB` · After unload: VRAM **`0.0 MiB`**, RAM avail `4,504.7 MiB` | After gen (F2): VRAM `4,337.0 MiB`, RAM avail `1,018.4 MiB` · After unload: VRAM **`0.0 MiB`**, RAM avail `4,862.8 MiB` |

---

## 4. Quality Evaluation (Actual Outputs & Honest Limitations)

- **A. Indonesian Conversation (Strong, Slightly Expressive):** Warm, fluent, natural Indonesian (`128` tokens, `finish=stop`) acknowledging both fatigue and the joy of fixing the bug. Slightly more emoji-rich (`😥`, `🎉`, `😊`) and asks two consecutive follow-up questions, which would need CASSANDRA's ACI question-budget prompt to stay restrained.
- **B. Reasoning (Incomplete Under `max_tokens=384`):** Correctly deduced all three programming languages (`Citra -> Kotlin`, `Budi -> Rust`, `Andi -> Python`), but spent too many tokens re-listing the variables and clues in LaTeX/Markdown before starting deduction, hitting `max_tokens=384` (`finish=length`) at Step 3 **before assigning any of the three projects** (`Aplikasi Mobile`, `Sistem RAG`, `Robotika`).
- **C. Coding Debug (Accurate Boolean Trace, Truncated Before Code Block):** Correctly explained why `if s > 0 or s <= 100:` fails across **every edge case** (`s=0`, `s=50`, `s=150`, `s=-10` — getting the negative-number trace 100% mathematically right, unlike `Qwen3.5-4B`'s `-5` slip), gave the exact valid condition `0 <= s <= 100`, and caught `ZeroDivisionError` when `count == 0`. However, verbose Markdown headings caused `finish=length` at `448` tokens right at `## Kode`, clipping the fixed code block (and it did not separately flag that `s > 0` alone would also exclude `0` once `or` is changed to `and`).
- **D. Tool Calling (`6/6` — `100%` Exact):**
  - `D1` (`3/3` PASS): Selected `search_academic_papers`, valid JSON, exact arguments `{"max_results": 5, "query": "Reciprocal Rank Fusion", "year_from": 2024}` (`med TTFT = 371.95 ms`).
  - `D2` (`3/3` PASS): Zero unnecessary tool calls; answered list vs tuple concisely in 2 clean Indonesian sentences (`med TTFT = 198.61 ms`).
- **E. Synthetic Personal Memory Attribution (`100%` Accurate & Ultra-Concise):** Concise `75`-token answer (`finish=stop`) cleanly attributing Cici's Public Health major to `OWNER (Aris)` (`OWNER_CONFIRMED`) and explicitly flagging Cici's sibling claim as unconfirmed (`SELF_CLAIMED`, not yet confirmed by Aris).
- **F. Multimodal Vision (Real `CUDA0` Image Encoding Verified; Strong F1–F3, Real Error on F4):**
  - `F1` (Scene description — `441` image tokens decoded in `379 ms`): Rich, accurate Indonesian description of the pour-over coffee scene (`finish=stop`).
  - `F2` (Screenshot understanding): **100% complete across all 4 questions (`finish=stop`)**, including exact bottom warning banner (`PERINGATAN: RAM headroom rendah — 1.4 GB tersedia dari 12 GB`) — **outperformed `Qwen3.5-4B`**, which truncated before item 4.
  - `F3` (OCR): **100% character-exact** across every receipt field (`TOKO TEKNOLOGI NUSANTARA`, `INV-2026-0482`, `14 Desember 2026`, `Kabel USB-C 2m - Rp 85.000`, `Stand Laptop Aluminium - Rp 195.000`, `Rp 280.000`, `X9K-47B`, `finish=stop`).
  - `F4` (Visual reasoning — **HONEST FAILURE**): Correctly identified `Beta (48)` and `Gamma (35)` above `30 tok/s` and `Beta (48)` as fastest, **but missed the 4th bar (`Delta = 19 tok/s`) entirely**, erroneously reporting `Alpha (22 tok/s)` as slowest and computing `48 - 22 = 26 tok/s` instead of the true **`48 - 19 = 29 tok/s`** (also clipped at `256` tokens during the final recap).

---

## 5. Audio Capability Note (Future Opportunity Only — Not Tested / Not Integrated)

Per Section 4 of the benchmark scope, **no voice or audio features were built, integrated, or tested in this milestone**.

For future roadmap awareness only: `mmproj-F16.gguf` for `Gemma 4 E4B` natively bundles a `~300M` 16 kHz audio encoder (`has audio encoder` confirmed in `llama-server` log, supporting up to 30 s audio input for ASR/AST in Google's Gemma 4 spec). Two practical caveats were observed in `llama-server`'s startup log:
1. `llama.cpp` currently marks Gemma 4 audio input as experimental (`W init_audio: audio input is in experimental stage and may have reduced quality`).
2. Bundling the audio encoder inside `mmproj-F16.gguf` increases multimodal projector size to `944.49 MiB` (vs `349.90 MiB` for `Qwen3.5-4B`'s vision-only `mmproj`), adding **`+702 MiB` peak VRAM** and **`+5.8 s` startup time** even when only vision is needed.

---

## 6. Experiment C Verdict

`Gemma 4 E4B Instruct Q4_K_M` is a **fast, capable local contender** with standout prompt processing (`1,613 tok/s`, ~1.8× faster than `Qwen3.5-4B`), ultra-low warm TTFT (`135.6 ms` text / `304.5 ms` vision), `6/6` tool-calling precision, clean memory attribution, and complete UI screenshot/OCR reading. However, on this 12 GB RAM + 6 GB VRAM laptop it exhibits **three concrete drawbacks vs `Qwen3.5-4B`**:
1. **Tighter 12 GB Host RAM startup sensitivity** (`4.64 GiB` file + `1,848 MiB` PLE requires `--lazy-mode on` AND `>= 3.7 GiB` free baseline RAM; failed safe startup at `3.15–3.22 GiB` free RAM).
2. **Higher multimodal vision VRAM (`4,337 MiB` vs `3,635 MiB`) and slower multimodal startup (`9.44 s` vs `3.62 s`)**.
3. **Missed the 4th bar (`Delta = 19`) on visual chart reasoning (`F4`)** and stopped earlier than `Qwen3.5-4B` on deductive logic (`B`) under identical token caps.
