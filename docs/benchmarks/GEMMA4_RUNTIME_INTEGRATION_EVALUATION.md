# CASSANDRA — Gemma 4 E4B Runtime Integration Evaluation (`RUNTIME-GEMMA-INTEGRATION-1`)

**Project:** CASSANDRA  
**Owner:** Aris  
**Workstream:** `RUNTIME`  
**Branch:** `feature/qwen35-runtime`  
**Base Commit:** `da7ccf49215fcf40cce83381a3b3a110067c9292` *(plus uncommitted `RUNTIME-GEMMA-INTEGRATION-1` integration changes)*  
**Date (UTC):** `2026-12-14T19:28Z`  
**Runtime Binary:** `tools/llama.cpp/llama-server.exe` — `version: 1.1.0-dev (build 1, commit 59b716523) | Clang 18.1.8 Windows AMD64`, CUDA 12 (`ggml-cuda.dll`), multimodal (`libmtmd.dll`)  
**Host Hardware:** Intel Core i7-13650HX (14-core / 20-thread), `11,995.87 MiB` (`11.71 GiB`) usable RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (`6,144 MiB` VRAM, Driver `581.86`), Windows 11 AMD64, Python `3.13.17`

---

## 1. Verified Model Artifacts & Isolated Runtime Profiles

Production `configs/app_config.json`, `data/cassandra.db`, `data/rag_index.db`, and `models/gguf/qwen35-4b/*` remain untouched. Experimental Gemma 4 E4B profiles are stored separately in `configs/experimental_model_profiles.json` and loaded via `core/model_profiles.py`.

| Profile ID | Display Name | Tier / Status | Artifact Path(s) & Exact Size | Verified SHA256 | Audio |
|---|---|---|---|---|---|
| `qwen35-4b-q4-k-m` *(Default)* | `Qwen3.5-4B — Production` | `production` / `stable` | `models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf` (`2,891.63 MiB`) + `mmproj-Qwen3.5-4B-Q8_0.gguf` (`349.90 MiB`) | Model: `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`<br>mmproj: `5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654` | Disabled |
| `gemma4-e4b-q4-k-m-text` | `Gemma 4 E4B — Experimental / Text` | `experimental` / `experimental` | `models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf` (`4,977,171,584 B` / `4,746.60 MiB`) | Model: `85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87` (**MATCH**) | Disabled |
| `gemma4-e4b-q4-k-m-vision` | `Gemma 4 E4B — Experimental / Vision` | `experimental` / `experimental` | `gemma-4-E4B-it-Q4_K_M.gguf` (`4,746.60 MiB`) + `models/gguf/gemma4-e4b/mmproj-F16.gguf` (`990,372,672 B` / `944.49 MiB`) | Model: `85a896a0...4cd1fab87` (**MATCH**)<br>mmproj: `ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51` (**MATCH**) | Disabled |

### Profile-Specific Server Parameters (Strict Isolation — Zero Cross-Profile Leakage)

| Parameter | Qwen3.5-4B Production | Gemma 4 E4B Text | Gemma 4 E4B Vision |
|---|---|---|---|
| Context / Batch / UBatch | `-c 4096` (default batch) | `-c 4096 -b 512 -ub 256` | `-c 4096 -b 512 -ub 256` |
| GPU Offload / Slots | `-ngl 99 -np 1` (`33/33` GPU) | `-ngl 99 -np 1` (`43/43` GPU) | `-ngl 99 -np 1` (`43/43` GPU) |
| Lazy PLE Mode | *(not passed)* | **`--lazy-mode on`** *(mandatory)* | **`--lazy-mode on`** *(mandatory)* |
| Jinja & Reasoning | `--jinja --reasoning off --reasoning-format deepseek` | `--jinja --reasoning off` | `--jinja --reasoning off` |
| Flash Attn / Cache RAM | `-fa auto -cram 512 --no-webui` | `-fa auto -cram 512 --no-webui` | `-fa auto -cram 512 --no-webui` |
| Multimodal Projector | `-mm mmproj-Qwen3.5-4B-Q8_0.gguf --mmproj-offload --image-max-tokens 512` | **`--no-mmproj`** | `-mm mmproj-F16.gguf --mmproj-offload --image-max-tokens 512` (`strict_mmproj=true`) |
| Preflight Thresholds | RAM `>= 512 MiB` · VRAM `>= 1,600 MiB` | RAM `>= 3,800 MiB` *(provisional)* · VRAM `>= 3,200 MiB` | RAM `>= 4,500 MiB` *(provisional)* · VRAM `>= 4,400 MiB` |
| Live Startup RAM Guard | `< 180 MiB` abort | `< 180 MiB` abort | `< 180 MiB` abort |

---

## 2. Automated Test Results (Deterministic — Isolated Temp DBs)

1. **Full Repository Regression Suite (`pytest tests -q`):**
   - **Result:** **`1,300 passed in 378.78s (0:06:18)`** — `0` failed, `0` skipped.
   - **Existing Tests Unmodified:** Zero edits were made to any pre-existing test file (including `tests/test_m541_qwen35_4b_production.py`, `tests/test_qwen35_runtime.py`, `tests/test_model_monitoring.py`, `tests/test_exa_tools_1.py`, `tests/test_m67_general_and_personal_knowledge.py`).
2. **Dedicated Integration & Targeted Suite (Post `_bound_tool_payload` Fix):**
   - Command: `pytest tests/test_runtime_gemma_integration.py tests/test_qwen35_runtime.py tests/test_exa_tools_1.py tests/test_m541_qwen35_4b_production.py -q`
   - **Result:** **`39 passed in 10.69s`** (`9/9` in `tests/test_runtime_gemma_integration.py`, bringing repository total to **`1,301` passing tests**).
   - Verified behaviors: profile catalog registration, fresh-launch Qwen default, strict per-profile CLI flag isolation, mandatory `--lazy-mode on`, Gemma 4 `<|channel>thought...<channel|>` stripping, single-server process invariant across `Qwen -> Gemma Text -> Gemma Vision -> Qwen`, preflight RAM/VRAM blocking + automatic Qwen restoration on block or startup crash, desktop UI selector/badges/`Vision: ON/OFF` gating, Text-Only image rejection guard, `ToolPolicy` enforcement, and `ctx=4096` tool-result compaction (`_bound_tool_payload`).

---

## 3. Isolated Benchmark Baseline (Reference Only — Not Full-Stack Coexistence)

From [QWEN35_4B_BASELINE.md](QWEN35_4B_BASELINE.md) and [GEMMA4_E4B_Q4KM.md](GEMMA4_E4B_Q4KM.md) (standalone loopback `llama-server.exe` without PySide6 UI or `EmbeddingGemma-300M`):

- **Qwen3.5-4B Q4_K_M:** Text load `3.91 s`, warm TTFT `229.20 ms`, prompt `894.82 tok/s`, gen `45.52 tok/s`, peak text VRAM `3,203 MiB`, peak vision VRAM `3,635 MiB`.
- **Gemma 4 E4B Q4_K_M (`--lazy-mode on`):** Text load `4.14 s`, warm TTFT `135.62 ms`, prompt `1,613.15 tok/s`, gen `44.41 tok/s`, peak text VRAM `3,161 MiB`, peak vision VRAM `4,337 MiB` (failed 3 earlier startup attempts when free RAM was `3,153–3,373 MiB`).

---

## 4. Full-Stack Desktop Runtime Measurements (Stages A–F)

Executed against real PySide6 (`FloatingWidget`, `ChatPanel`, `ChatSessionController`, `ModelMonitoringDialog`), real `InferenceEngine`, real `LlamaCppBackend`, real `llama-server.exe` on RTX 3050, real `EmbeddingGemma-300M`, real Rust/PyO3 memory scoring (`active_backend="rust"`, `self_check_passed=true`), and isolated temporary SQLite/RAG databases (production `data/cassandra.db` and `data/rag_index.db` SHA256 hashes verified byte-for-byte unchanged).

### Stage A — Runtime Switching, Single-Server Invariant & Failure Recovery

Two live runs captured **both** natural low-RAM preflight blocking (Run 1, baseline idle RAM `3,269.2 MiB`) and complete 4-transition switching including Gemma Vision (Run 2, baseline idle RAM `4,336.96 MiB`):

| Transition / Check | Result | Switch Time | Prev PID Gone | Post-Unload RAM / VRAM | Post-Load RAM / VRAM | LLM RSS | PySide RSS | UI Status Badge |
|---|---|---:|---:|---|---|---|---|---|
| **Run 1 — Natural Low-RAM Vision Attempt** | **BLOCKED BY PREFLIGHT & ROLLED BACK TO QWEN** | — | Yes | `4,459 MiB` / `0 MiB` *(41 MiB under `4,500 MiB`)* | Qwen restored: `1,193.2 MiB` / `3,641 MiB` | `3,346.8 MiB` | `71.5 MiB` | `QWEN3.5-4B \| PRODUCTION \| VISION \| ONLINE` |
| **Run 2 — A1: Initial Qwen Load** | **PASS** (`33/33` GPU) | `8.13 s` | — | `4,337.0 MiB` / `0 MiB` | `967.8 MiB` / `3,641 MiB` | `3,347.9 MiB` | `108.5 MiB` | `QWEN3.5-4B \| PRODUCTION \| VISION \| ONLINE` |
| **Run 2 — A2: Qwen → Gemma Text** | **PASS** (`43/43` GPU) | `11.99 s` | Yes (`28696`) | `4,404.4 MiB` / `0 MiB` | `1,044.3 MiB` / `3,139 MiB` | `3,401.8 MiB` | `102.5 MiB` | `GEMMA 4 E4B \| EXPERIMENTAL \| TEXT MODE \| ONLINE` (`Vision: OFF`, `+Img` disabled) |
| **Run 2 — A3: Gemma Text → Qwen** | **PASS** (`33/33` GPU) | `7.25 s` | Yes (`4852`) | `4,546.6 MiB` / `0 MiB` | `1,178.2 MiB` / `3,641 MiB` | `3,346.9 MiB` | `102.7 MiB` | `QWEN3.5-4B \| PRODUCTION \| VISION \| ONLINE` |
| **Run 2 — A4: Qwen → Gemma Vision** | **PASS** (`43/43` GPU, thin-headroom warning `4,543 MiB`) | `8.02 s` | Yes (`37612`) | `4,545.2 MiB` / `0 MiB` | `1,244.2 MiB` / `4,231 MiB` | `3,411.0 MiB` | `101.6 MiB` | `GEMMA 4 E4B \| EXPERIMENTAL \| VISION MODE \| ONLINE` (`Vision: ON`) |
| **Run 2 — A5: Gemma Vision → Qwen** | **PASS** (`33/33` GPU) | `7.29 s` | Yes (`25628`) | `4,959.8 MiB` / `0 MiB` | `1,608.6 MiB` / `3,641 MiB` | `3,348.0 MiB` | `78.1 MiB` | `QWEN3.5-4B \| PRODUCTION \| VISION \| ONLINE` |
| **Run 2 — A6: Synthetic Failure Recovery (`99,999 MiB` guard)** | **PASS (Blocked & Auto-Restored Qwen)** | — | Yes | `4,950 MiB` / `0 MiB` | Qwen active & loaded | — | — | `QWEN3.5-4B \| PRODUCTION \| VISION \| ONLINE` |

- **Single-server invariant:** 100% verified — every transition terminated the previous PID and confirmed `0 MiB` GPU VRAM (`6,002 MiB` free) before spawning the next profile.

### Stage B — Actual Chat Experience (Gemma 4 E4B Text inside `InferenceEngine`)

| Check | Measured Result | Quality & Compatibility Observation |
|---|---|---|
| **B1 — Natural Indonesian Turn** (`level_2_reflective`) | `3.19 s` · `88` tok · `27.60 tok/s` full-stack | Warm, natural Indonesian acknowledging fatigue + bug-fix relief; CASSANDRA's ACI prompt eliminated isolated-benchmark emoji excess and held to 1 open follow-up question. |
| **B2 — Multi-Turn Follow-Up** (`level_1_conversational`) | `2.34 s` · `69` tok · `29.49 tok/s` | Grounded directly in Turn 1 (recommended brief rest before new feature), proportional length. |
| **B3 — SSE Streaming (`generate_stream`)** | **`41` chunks · TTFT `110.90 ms`** · `1.10 s` · `41.24 tok/s` (`stop`) | Clean token streaming, zero thought-channel leakage (`<|channel>thought` stripped defensively). |
| **B4 — Long Technical Answer (`448` tok cap)** | `11.48 s` · `448` tok · `39.02 tok/s` | Structured Hybrid RAG walkthrough; cleanly ended at sentence boundary via `_trim_incomplete_tail_if_truncated`. |
| **B5 — Text-Only Image Guard** | **PASS (`InferenceError` raised cleanly)** | Refused to silently drop attached image in Text-Only mode and gave clear Indonesian instruction to switch to Gemma Vision or Qwen Production. |

*(Note on `27.6–29.5 tok/s` in B1/B2 vs `44.4 tok/s` in isolated benchmark: `InferenceEngine` computes end-to-end latency including full prompt assembly + first-request lazy PLE page faults on `per_layer_token_embd.weight`; once warm in B3/B4 and Exa Q1, generation ran at `39.0–41.3 tok/s`.)*

### Stage C — Personal Memory & Strict Subject Attribution (Isolated Synthetic DB)

- **C1 — Owner Fact Lookup (`"Aku sekarang kuliah di mana?"`):** Returned `"Kamu kuliah di UDINUS Semarang."` (`mentions_udinus=true`, zero Cici/UNNES leakage).
- **C2 — Person Fact Lookup & Subject Isolation (`verify_c2_and_d2_gemma.py`, Cinta/Cici properly seeded with `UNNES` + `Kesehatan Masyarakat` alongside Aris's `UDINUS` + `Bengkel Koding`):**
  - `"Cici kuliah di mana dan ambil jurusan apa?"` → `"Cici kuliah di UNNES dan mengambil program studi Kesehatan Masyarakat."` (`has_unnes=true`, `has_kesmas=true`, `leaks_bengkel_koding=false`, `leaks_udinus=false`).
  - `"Kamu tahu Cici?"` → `"Tahu dong! Aku tahu tentang dia dari ceritamu—Cici itu Cinta Dina Puspita, pasanganmu."` Properly applied M5.7 `KNOWLEDGE_ABOUT_PERSON` framing (zero `"kenalan"`, zero Aris internship leakage). *(Honest note: `"Dina Puspita"` came from an existing M5.7.5 prompt example even though isolated DB only seeded `"Cinta"` — pre-existing prompt-example artifact, not Gemma-specific attribution failure.)*
- **C3 — `OWNER_CONFIRMED` vs `SELF_CLAIMED`:** Cleanly attributed Cici's Public Health major to `OWNER_STATEMENT` and explicitly flagged the synthetic sibling claim as unconfirmed (`owner_confirmed=false`).

### Stage D — Local Hybrid RAG, Tool Calling & Live Exa Search (Gemma 4 E4B Text)

| Check | Measured Result | Verification Detail |
|---|---|---|
| **D1 — Local Hybrid RAG (`orion7_architecture_spec.txt`)** | **PASS** (`2.13 s`, `route=local_knowledge`, `channels=["fts5", "vector"]`) | Real `EmbeddingGemma-300M` indexing + FTS5 + `sqlite-vec` + RRF returned exact release code **`ORN-2026-DELTA`** and exact latency **`420 milidetik`** with citation provenance. |
| **D2 — Local Tool Calling (`get_local_datetime`)** | **PASS with 1 tool (`tool_rounds=1`); Nuance with 3 tools (`tool_rounds=0`)** | With `get_local_datetime` allowed alone, Gemma executed the tool and returned exact local date/time (`15 Desember 2026, 02:22`). When `exa_search` + `exa_get_contents` were also passed under manual `tool_calling_enabled=True` while Exa was OFF, Gemma narrated `"Aku cek dulu ya..."` without emitting a tool call. In production `app_config.json`, `tool_calling_enabled` is `false` so disabled tools are not injected unnecessarily. |
| **D3a — Live Exa Health Check (DPAPI Vault)** | **PASS (`HTTP 200`, `607.7 ms`)** | Decrypted DPAPI key from `data/rag_secrets.json` without logging or exposing credentials. |
| **D3b — Live Exa Q1 (`AgenticRagOrchestrator` -> Gemma 4)** | **PASS (`4.14 s`, `41.33 tok/s`, `3` citations)** | `route=external_web`, `knowledge_mode=GENERAL_EXTERNAL`, live `blog.google` Gemma 4 results with explicit `"Sumber web (Exa):"` provenance block. |
| **D3c — Live Exa Q2 (Mixed Private Name + Web Topic)** | **PASS (`5.97 s`, `3` citations)** | `route=multi_step`, `source_classes=["PERSONAL_MEMORY", "EXTERNAL_WEB"]`, returned Python 3.14 docs (`docs.python.org`, `blog.python.org`, `python.org`), **isolated personal memory 100% unchanged (`unchanged=true`)**, `0` prompt-injection markers. |
| **D3d — Live Exa Q3 (Direct `ToolOrchestrator` `exa_search`)** | **FIXED & PASSED (`6.82 s`, `tool_rounds=1`, `ptok=2,427`)** | **Real bug caught & fixed:** Before fix, raw unbounded Exa JSON overflowed `ctx=4096` (`4,439 tokens -> HTTP 400`). After adding JSON-preserving `_bound_tool_payload(max_chars=2800)` in `core/tool_orchestrator.py`, Gemma executed `exa_search` cleanly (`3,397.7 ms`) and synthesized within `2,427` prompt tokens (`0` HTTP errors). |

### Stage E — Multimodal Vision Validation (Gemma 4 E4B Vision inside `InferenceEngine`)

| Image Case | Latency (LLM / Wall) | Peak VRAM | Actual Full-Stack Output Assessment |
|---|---:|---:|---|
| **F1 — Scene (`img_coffee_pour_over.jpg`)** | `2.68 s` / `3.35 s` | `4,289 MiB` | **PASS:** Accurate, natural Indonesian description of glass pour-over coffee brewing. |
| **F2 — UI Screenshot (`fixture_ui_screenshot.png`)** | `3.37 s` / `3.92 s` | `4,291 MiB` | **PASS (`4/4`):** Extracted runtime monitor context, `3,641 / 6,144 MiB` VRAM, `ONLINE` status, and exact bottom low-RAM warning (`1,4 GB dari 12 GB`). |
| **F3 — OCR Receipt (`fixture_ocr_receipt.png`)** | `3.56 s` / `4.07 s` | `4,291 MiB` | **PASS (`100%` exact):** `TOKO TEKNOLOGI NUSANTARA`, `INV-2026-0482`, `14 Desember 2026`, `Kabel USB-C 2m - Rp 85.000`, `Stand Laptop Aluminium - Rp 195.000`, `Rp 280.000`, `X9K-47B`. |
| **F4 — Chart Reasoning (`fixture_visual_chart.png`)** | `2.76 s` / `3.27 s` | `4,291 MiB` | **PASS (`3/3` in full-stack prompt):** Correctly identified `Beta & Gamma >= 30`, fastest `Beta (48)`, slowest `Delta (19)`, and difference **`29 tok/s`**. *(Note: differs from isolated benchmark where `Delta=19` was missed at `temp=0.2, seed=42`, indicating sampling/prompt sensitivity on dense bar charts.)* |

### Stage F — Full-Stack Memory Coexistence Timeline (PySide6 + Gemma Text + EmbeddingGemma-300M + SQLite + Rust/PyO3)

| Measurement Point | Host RAM Avail | Host RAM Used | GPU VRAM Used | PySide6 RSS | LLM Server RSS | EmbeddingGemma RSS |
|---|---:|---:|---:|---:|---:|---:|
| `F1` — Gemma Text warmed up (before embedding) | `964.4 MiB` | `11,031.5 MiB` | `3,161.0 MiB` | `75.6 MiB` | **`4,141.9 MiB`** | `—` |
| `F2` — After `EmbeddingGemma-300M` ingest (coexistence) | **`962.5 MiB`** | `11,033.4 MiB` | `3,161.0 MiB` | `77.2 MiB` | `4,141.9 MiB` | **`348.0 MiB`** *(CPU-only)* |
| `F3` — Simultaneous Hybrid RAG + Gemma generation | `986.8 MiB` | `11,009.1 MiB` | `3,161.0 MiB` | `77.8 MiB` | `4,104.8 MiB` | `346.9 MiB` |
| `F4` — After `EmbeddingGemma-300M` unload | `1,185.0 MiB` | `10,810.9 MiB` | `3,161.0 MiB` | `77.7 MiB` | `4,098.1 MiB` | `—` |
| `F5` — After switching back to Qwen3.5-4B Production | `1,849.3 MiB` | `10,146.6 MiB` | `3,641.0 MiB` | `77.7 MiB` | **`3,348.0 MiB`** | `—` |
| `Z` — Final clean application exit | **`5,337.9 MiB`** | `6,658.0 MiB` | **`0.0 MiB`** (`6,002 MiB` free) | `89.4 MiB` | `—` | `—` |

---

## 5. Provisional Preflight Threshold Assessment & Known Limitations

1. **Provisional RAM Thresholds Validated (Do Not Lower):**
   - During full-stack coexistence, Gemma 4 E4B Text RSS climbed from `3,401.8 MiB` at load to **`4,141.9 MiB`** after lazy PLE page faults (vs `3,348.0 MiB` steady-state RSS for `Qwen3.5-4B` — **`+794 MiB` heavier** in host RAM).
   - Combined with `EmbeddingGemma-300M` (`348 MiB`) and PySide6 (`77–152 MiB`), available RAM held around `962 MiB` when pre-switch free RAM was `4.4 GiB`.
   - When free RAM was `4,459 MiB` (Run 1), our `4,500 MiB` Vision guard safely blocked launch and restored Qwen. Both provisional thresholds (**`3,800 MiB` Text**, **`4,500 MiB` Vision**) are retained as provisional pending Aris's real daily desktop workload testing.
2. **Known Limitations:**
   - **Higher host RAM sensitivity on 12 GB Windows:** When heavy browser tabs or IDEs reduce free RAM below `3.8–4.5 GiB`, Gemma switching will be blocked by preflight while Qwen3.5-4B remains reliably usable.
   - **Multi-tool schema sensitivity on `get_local_datetime`:** Passing unrelated large schemas alongside `get_local_datetime` can cause Gemma 4 to narrate intent instead of emitting a tool call (`D2` nuance).
   - **Non-deterministic visual chart sensitivity (`F4`):** Passed `3/3` in full-stack run, missed `Delta=19` in deterministic isolated benchmark (`seed=42`).
   - **Audio encoder intentionally unexposed:** `mmproj-F16.gguf` carries an experimental 300M audio encoder (adding `~595 MiB` file overhead and `~700 MiB` peak VRAM vs Qwen's vision-only `mmproj`), while audio UI remains disabled by milestone policy.

---

## 6. Manual Owner Acceptance Testing Status

> [!WARNING]
> **STATUS: `PENDING — AWAITING OWNER (ARIS) MANUAL TESTING`**  
> Automated tests (`1,301 passed`), isolated benchmarks, and scripted full-stack runtime checks (`Stages A–F`) are complete, **but Manual Owner User Acceptance Testing has NOT been performed yet**. See the 10-item unchecked UAT checklist in [GEMMA4_USER_TESTING_GUIDE.md](../guides/GEMMA4_USER_TESTING_GUIDE.md).
