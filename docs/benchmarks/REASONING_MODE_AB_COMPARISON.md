# CASSANDRA — Gemma 4 E4B Full-VRAM D3 Reasoning Mode & Budget A/B Comparison

**Date:** 2026-12-18  
**Workstream:** RUNTIME / ACI — Deliberate Response & Reasoning Optimization  
**Hardware:** Windows 11, Intel 14-core / 20-thread, 12 GB RAM (11.71 GiB usable), NVIDIA RTX 3050 Laptop 6 GB VRAM  
**Runtime Binary:** `tools/llama.cpp/llama-server.exe` — `version: 1.1.0-dev (build 1, commit 59b716523)` (Clang 18.1.8, Windows AMD64)  
**Model Artifact:** `models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf` (`4,977,171,584` bytes, SHA-256 `85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87`)  
**Production DB Untouched:** `data/cassandra.db` SHA-256 unchanged before and after (`402e9553c00c4206c435588ac3c0122a13e17f111c19fd9deba46080c61d2b48`, `PRAGMA integrity_check = ok`).

---

## 1. Installed Runtime & Gemma 4 Jinja Template Audit

Direct inspection of `llama-server.exe --help` and the embedded GGUF `tokenizer.chat_template` confirmed exact native support on our installed binary:

| Capability | Installed Support | Verified Behavior |
|---|---|---|
| `--reasoning [on\|off\|auto]` | **Supported** | `off` disables thinking globally; `on` forces thinking; `auto` honors per-request `chat_template_kwargs.enable_thinking`! |
| `--reasoning-format deepseek` | **Supported** | Parses Gemma 4 `<\|channel>thought...<channel\|>` into `delta.reasoning_content`, keeping `delta.content` 100% clean (**0 tag leaks** across all runs). |
| `--reasoning-budget N` | **Supported (server startup flag)** | Caps hidden thinking at `~N` tokens (`256`, `512`, `768`) and closes `<channel\|>` cleanly. **Important finding:** Per-request JSON `reasoning_budget` is ignored by build `59b716523`; only startup `--reasoning-budget` is enforced. |
| `chat_template_kwargs.enable_thinking` | **Supported (with `--reasoning auto`)** | GGUF Jinja template reads `{%- set enable_thinking = enable_thinking \| default(false) -%}` and prepends `<\|think\|>\n` at the top of `<\|turn>system\n` when `true`. |
| Gemma 4 `<\|channel>thought` stripping | **Native in Jinja + Backend** | Jinja `strip_thinking()` strips prior turns' channels; `LlamaCppBackend` additionally strips `<\|channel>thought...<channel\|>` and `<think>...</think>` in both non-streaming and chunk-boundary streaming paths. |

---

## 2. Isolated Experimental Setup

All five runs used the **identical verified D3 Full-VRAM placement** (`-ngl 99 -c 4096 -b 256 -ub 128 -np 1 --jinja -fa auto -cram 512 --lazy-mode off --load-mode dio -fit off -ot "token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0" --no-mmproj --no-webui`), varying **only** the thinking configuration. Production `configs/runtime_profiles.json` was untouched; the isolated experimental profile is stored in `configs/experimental_gemma4_thinking_profile.json`.

Every configuration achieved identical **100% GPU residency**:
- `CUDA0 model buffer = 4,731.51 MiB`
- `CPU_Mapped model buffer = 0.0 MiB`
- `Dedicated VRAM used = 4,959.0 MiB`
- `Orphan llama-server.exe after shutdown = 0`

---

## 3. Five-Config A/B Benchmark Matrix (Raw Model Level)

Prompt set (`seed=42`, `temperature=0.35`, `cache_prompt=false`):
- `p1_quick_thanks`: `"Terima kasih, Cassandra."` (`max_tokens=128`, 1 slot)
- `p2_multi_owner_facts`: `"Siapa nama lengkapku, aku kuliah di mana, dan sekarang semester berapa?"` (`max_tokens=1024`, 3 slots)
- `p3_multi_dob_age_next`: `"Aku lahir tanggal berapa, berapa umurku sekarang, dan kapan ulang tahunku berikutnya?"` (`max_tokens=1024`, 3 slots)
- `p4_coding_multi_intent`: `"Temukan bug ini, jelaskan penyebabnya, perbaiki, dan berikan contoh test..."` (`max_tokens=1400`, 4 slots)
- `p5_analysis_multi_part`: `"Jelaskan penyebab utama mengapa indeks SQLite FTS5 bisa gagal menangkap sinonim, berikan solusi praktisnya..., dan buat contoh singkat alur implementasinya."` (`max_tokens=1400`, 3 slots)

| Config | Boot (s) | VRAM (MiB) | RAM Free (MiB) | Slots Hit | Thought Leaks | `p1` TTFT Vis / Total | `p2` Think / Vis Tok / Total | `p3` Think / Vis Tok / Total | `p4` Think / Vis Tok / Total | `p5` Think / Vis Tok / Total |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| **Baseline (`--reasoning off`)** | `10.79` | `4,959` | `2,361` | **14 / 14** | `0` | `158 ms` / `0.61 s` | `0 / 79` / `1.88 s` | `0 / 134` / `3.11 s` | `0 / 1,210` / `27.46 s` (`stop`) | `0 / 1,400` / `31.76 s` (`len`) |
| **`--reasoning on`, budget `256`** | `11.05` | `4,959` | `2,566` | `12 / 14` | `0` | **EMPTY (`0 vis tok`!)** | `259 / 67` / `7.43 s` | `259 / 96` / `8.04 s` (**WRONG `2026`!**) | `256 / 1,144` / `31.79 s` (`len`) | `256 / 1,144` / `31.86 s` (`len`) |
| **`--reasoning on`, budget `512`** | `11.06` | `4,959` | `2,801` | `13 / 14` | `0` | **EMPTY (`0 vis tok`!)** | `299 / 68` / `8.35 s` | `515 / 97` / `13.89 s` (`2027` OK) | `512 / 888` / `31.78 s` (`len`) | `512 / 888` / `31.91 s` (`len`) |
| **`--reasoning on`, budget `768`** | `10.53` | `4,959` | `2,904` | `12 / 14` | `0` | **EMPTY (`0 vis tok`!)** | `299 / 68` / `8.34 s` | `589 / 113` / `15.94 s` (`2027` OK) | `769 / 631` / `31.75 s` (**cut off test!**) | `722 / 678` / `31.83 s` (`len`) |
| **`--reasoning auto`, budget `512`** *(QUICK=off, DELIB/DEEP=on)* | `10.72` | `4,959` | `2,887` | **14 / 14** | `0` | **`151 ms` / `0.60 s`** (`0 think`) | `299 / 68` / `8.38 s` | `515 / 97` / `13.90 s` (`2027` OK) | `512 / 888` / `31.90 s` (`len`) | `512 / 888` / `31.86 s` (`len`) |

Generation throughput remained rock-steady at **`43.8–45.0 tok/s`** across all five configurations.

---

## 4. Key Empirical Findings & Invariants Discovered

1. **Always-On `--reasoning on` Breaks Short `QUICK` Turns (`vis_tok = 0`):**
   When `max_tokens <= reasoning_budget` (e.g., `p1_quick_thanks` with `max_tokens=128`), Gemma spends all 128 tokens inside `<|channel>thought` and finishes with `finish_reason="length"` and **zero visible text**.
   - **Hard Invariant Added to `LlamaCppBackend`:** Whenever `enable_thinking=True` on a server with `reasoning_budget = B > 0`, `LlamaCppBackend` automatically reserves visible headroom (`max_tokens >= B + max(320, requested_max_new_tokens)`, capped safely inside `context_length`).
2. **Per-Request Toggle Works Cleanly Under `--reasoning auto --reasoning-format deepseek --reasoning-budget 512`:**
   - Probe `enable_thinking=false` on the `auto_budget512` server: `0` thinking tokens, `151–188 ms` visible TTFT, `0.60–0.99 s` total (identical to `--reasoning off`).
   - Probe `enable_thinking=true` on the same server: `<= 512` thinking tokens cleanly routed to `reasoning_content`, `0` leaked tags.
3. **Budget `256` Hurts Multi-Step Date Accuracy; Budget `768` Starves Long Visible Code:**
   - At `budget=256`, Gemma cut off mid-thought on `p3` and hallucinated `"1 September 2026"` instead of `"1 September 2027"` — proving why deterministic date arithmetic (`core/birth_dates.py`) must NEVER be left to LLM arithmetic alone.
   - At `budget=768`, thinking consumed `769` of `1,400` tokens on `p4`, truncating the `test_example` slot.
   - **`budget=512` under `--reasoning auto`** is the clear sweet spot among thinking budgets (`14/14` slots, `0` leaks, instant `QUICK` turns, zero unnecessary follow-ups on `p2`/`p3`).
4. **Why Reasoning Alone Is Not Enough:**
   Even at `budget=512`, raw thinking adds `+6.5 s` to `+10.8 s` on factual queries that deterministic grounding + completeness validation already answer accurately in `1.9–2.7 s` (see `GEMMA_DELIBERATE_RESPONSE_EVALUATION.md` for the full-stack head-to-head comparison).
