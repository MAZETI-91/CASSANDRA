# CASSANDRA M5.4 — Local Model Evaluation Report (`Qwen3.5-2B` vs `Qwen3.5-4B`)

- **Evaluation ID:** `cassandra_m54_qwen35_2b_vs_4b`
- **Date (UTC):** `2026-12-12`
- **Branch:** `feature/qwen35-runtime`
- **Hardware Environment:** Windows 11, 12 GB System RAM (`11,996 MiB` total), NVIDIA GeForce RTX 3050 6 GB Laptop GPU (`6,144 MiB` total VRAM), Python `3.13.17`
- **Privacy Compliance:** 100% local execution via `llama.cpp` CUDA (`127.0.0.1` only). Zero cloud LLM APIs. All evaluation stories use synthetic identities on isolated temporary SQLite databases. Production `data/cassandra.db` personal memory was not modified.
- **Active Production Model Status:** **`qwen35-2b-q4-k-m` remains active (`stable`, `active: true`)**. **`qwen35-4b-q4-k-m` is registered strictly as `experimental` (`active: false`)** pending the user's personal blinded review and explicit promotion approval.

---

## 1. Model Metadata & Checksum Verification

| Field | Production Model (`Qwen3.5-2B Q4_K_M`) | Experimental Candidate (`Qwen3.5-4B Q4_K_M`) |
|---|---|---|
| **Registry Model ID** | `qwen35-2b-q4-k-m` | `qwen35-4b-q4-k-m` |
| **Display Name** | `Qwen3.5-2B Q4_K_M` | `Qwen3.5-4B Q4_K_M` |
| **Registry Status / Active** | `stable` / `true` (default active) | `experimental` / `false` |
| **Official Base Model** | `Qwen/Qwen3.5-2B` | `Qwen/Qwen3.5-4B` |
| **GGUF Source Repo** | Official GGUF (`models/gguf/qwen35-2b/`) | `https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF` |
| **Local Path** | `models/gguf/qwen35-2b/Qwen3.5-2B-Q4_K_M.gguf` | `models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf` |
| **File Size** | `1,312,164,352` bytes (`1.312 GB` / `1.222 GiB`) | `3,032,091,584` bytes (`3.032 GB` / `2.824 GiB`) |
| **Expected SHA256** | `9a3d0aa6c920f096441139b6a254542da855223fdad06855ea00c6c087fd713d` | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |
| **Verified SHA256 Match** | **MATCH** | **MATCH (100% exact)** |
| **GGUF Architecture** | `qwen35` | `qwen35` |
| **GGUF Blocks / Layers** | `24` blocks (`26` llama.cpp offload layers) | `32` blocks (`33` llama.cpp offload layers) |
| **GGUF Tensor Count** | `322` | `426` |
| **Native Context Length** | `262,144` | `262,144` |
| **Embedded Chat Template** | `true` (Jinja non-thinking supported) | `true` (Jinja non-thinking supported) |
| **MTP / Vision Projector** | None downloaded (`--no-mmproj`) | None downloaded (`--no-mmproj`) |
| **LoRA Adapters Attached** | None (`adapter_path: null`) | None (`adapter_path: null`) |

---

## 2. Existing `llama.cpp` Runtime Compatibility

- **Binary Tested:** `tools/llama.cpp/llama-server.exe` (existing signed local build — **no binary upgrade or replacement was required**).
- **Version:** `version: 1.1.0-dev (build 1, commit 59b716523)`, built with `Clang 18.1.8 for Windows AMD64`.
- **Architecture Support:** `qwen35` hybrid architecture loaded cleanly on attempt #1 without errors.
- **Chat Template & Non-Thinking Mode:** `--jinja` + `chat_template_kwargs: {"enable_thinking": false}` worked cleanly on both models (`40/40` responses with zero `<think>` tag leakage).
- **CUDA Support:** RTX 3050 6 GB CUDA backend offloaded **100% of layers** (`33/33` for 4B, `26/26` for 2B) cleanly.
- **Monitoring Differentiation:** Verified in Evaluation B that `ModelMonitor.list_inference_logs()` records exact `model_id` (`qwen35-2b-q4-k-m` vs `qwen35-4b-q4-k-m`) per inference request.

---

## 3. Hardware-Constrained Runtime Evaluation (RTX 3050 6 GB + 12 GB RAM)

Both models were benchmarked strictly **one server at a time** (complete unload + VRAM verification between models) starting at **`context_length = 8192`** and **`n_gpu_layers = 99`** (maximum safe GPU offload), executing a 5-turn Indonesian multi-turn stability probe.

| Hardware Metric | `Qwen3.5-2B Q4_K_M` (`ctx=8192`) | `Qwen3.5-4B Q4_K_M` (`ctx=8192`) | Delta / Observation |
|---|---:|---:|---|
| **Loaded on 1st Attempt (`ctx=8192, ngl=99`)** | **Yes** | **Yes** | No context reduction or partial CPU offload needed |
| **Startup + Model Load Time** | `6.02 s` | `9.09 s` | `+3.07 s` (still fast for preloaded desktop startup) |
| **GPU Layers Offloaded** | `26 / 26` (`100%`) | `33 / 33` (`100%`) | Full CUDA offload on RTX 3050 6 GB |
| **VRAM Baseline Before Load** | `0.0 MiB` (`6002 MiB` free) | `0.0 MiB` (`6002 MiB` free) | Clean GPU state |
| **VRAM After Load** | `1,479.0 MiB` | `3,371.0 MiB` | `+1,892 MiB` (includes KV cache + CUDA buffers) |
| **VRAM Peak During Inference** | `1,481.0 MiB` (`24.1%`) | `3,375.0 MiB` (`54.9%`) | **`2,627 MiB` free VRAM headroom** remains |
| **VRAM After Unload** | `0.0 MiB` | `0.0 MiB` | Clean process termination & full VRAM release |
| **System RAM Available Before Load** | `5,067.1 MiB` | `5,166.2 MiB` | — |
| **System RAM Available Post-Load** | `3,541.0 MiB` | `1,855.3 MiB` | 4B mmap/host staging uses `~3.31 GB` host RAM |
| **System RAM Min Available During Inference** | `3,332.2 MiB` | **`1,427.9 MiB`** | Above `512 MiB` guard, but tight under heavy multitasking |
| **System RAM Available After Unload** | `5,264.6 MiB` | `5,312.1 MiB` | Full RAM recovery upon unload |
| **Average System CPU During Inference** | `4.0%` | `5.2%` | Negligible CPU load thanks to 100% GPU offload |
| **5-Turn Probe Prompt Processing Speed** | `341.94 tok/s` | `275.43 tok/s` | — |
| **5-Turn Probe Generation Speed** | `62.33 tok/s` | `31.75 tok/s` | ~2x slower than 2B, still ~3x faster than reading speed |
| **5-Turn Multi-Turn Stability** | `5 / 5` PASS | `5 / 5` PASS | Zero errors, timeouts, or crashes |

> **Key Hardware Finding:** Contrary to naive weight-size estimates (`3.03 GB` GGUF), `Qwen3.5-4B Q4_K_M` at `ctx=8192` uses **`3,375 MiB` peak VRAM** (very safe on RTX 3050 6 GB with `2.6 GB` headroom), while **12 GB Windows 11 System RAM** is the actual tightening constraint (`1,427.9 MiB` min available RAM during inference vs `3,332.2 MiB` for 2B).

---

## 4. Benchmark Methodology (Fair Comparison)

Reproducible harness: `scripts/eval_m54_model_comparison.py`  
Full raw results + blinded key: `data/evaluations/m54_model_comparison.json`  
Blinded human review workbook: `docs/M5_4_CONVERSATIONAL_BENCHMARK.md`

- **40 Synthetic Scenarios across 5 Domains (8 scenarios each):**
  - `A_casual` (`A01–A08`): Greetings, humor, informal Indonesian, short everyday chat, topic shift, new-name intro.
  - `B_emotional` (`B01–B08`): Self-doubt, frustration, disappointment, conflict, listening-only without advice, vague tiredness, boundary decline, explicit practical request.
  - `C_context` (`C01–C08`): First- vs third-person attribution, singular pronoun `"dia"`, alias linking (`Kirana`/`Kiki`), user attribution correction (`"Bukan aku yang marah, tapi dia."`), recap reconstruction, chronology correction, plural `"mereka"` for 2 distinct people (`Bima` & `Raka`), ambiguous pronoun clarification.
  - `D_memory` (`D01–D08`): Cross-session recall via nickname, unresolved self-doubt thread, multi-event person linking, honoring `UNKNOWN_INFORMATION`, avoiding repeated questions, relationship transition (`ex_partner`), honesty when no memory exists, preferred name vs full legal name.
  - `E_quality` (`E01–E08`): Proportionality on `"Oke sip."`, avoiding irrelevant memory boasting, no assistant experience hallucination, direct technical explanation without Markdown, structured deep talk, natural Indonesian, neutral news without assumptions, non-repetitive empathy.
- **Identical Generation Parameters (Evaluation A):** `context_length=4096`, `temperature=0.45`, `top_p=0.8`, `top_k=20`, `repeat_penalty=1.08`, `enable_thinking=False`, fixed per-scenario `seed = 42 + idx`.

---

## 5. Evaluation A — Model-Level Comparison (40 Scenarios)

### Quantitative Summary

| Metric (40 Scenarios, `ctx=4096`, Fixed Seeds) | `Qwen3.5-2B Q4_K_M` | `Qwen3.5-4B Q4_K_M` |
|---|---:|---:|
| **Automated Diagnostic Checks Passed** | `39 / 40` (`97.5%`) | **`40 / 40` (`100.0%`)** |
| **Zero Markdown Artifacts** | `40 / 40` | `40 / 40` |
| **Zero `<think>` Leakage** | `40 / 40` | `40 / 40` |
| **Zero Assistant Bodily Hallucinations** | `40 / 40` | `40 / 40` |
| **Singular / Plural Reference Check** | `39 / 40` (`C02` used `"mereka"`) | **`40 / 40`** |
| **Expected Grounding Hit Rate** | `40 / 40` | `40 / 40` |
| **Average Turn Latency** | **`1,113.8 ms`** (`1.11 s`) | `2,139.0 ms` (`2.14 s`) |
| **Average Prompt Processing Speed** | `2,193.3 tok/s` | `1,019.1 tok/s` |
| **Average Generation Speed** | **`70.09 tok/s`** | `33.08 tok/s` |

### Domain Breakdown

| Domain (8 Scenarios Each) | 2B Pass | 4B Pass | 2B Avg Words | 4B Avg Words | 2B Latency | 4B Latency |
|---|---:|---:|---:|---:|---:|---:|
| **A — Casual Indonesian** | 8/8 | 8/8 | 27.6 | 26.8 | 769 ms | 1,593 ms |
| **B — Emotional Conversation** | 8/8 | 8/8 | 69.1 | **47.0** | 1,484 ms | 2,397 ms |
| **C — Context Understanding** | 7/8 | **8/8** | 41.4 | **34.1** | 1,026 ms | 1,901 ms |
| **D — Longitudinal Memory** | 8/8 | 8/8 | 38.2 | **33.9** | 954 ms | 1,817 ms |
| **E — Response Quality** | 8/8 | 8/8 | 60.8 | 67.8 | 1,336 ms | 2,987 ms |

### Notable Qualitative Differences Observed (Verbatim Examples)

1. **Listening Without Preaching (`B05` — *"Aku cuma pengen curhat aja ya, jangan kasih saran dulu."*):**
   - **2B (101 words):** Produced a 3-paragraph counselor-style monologue (*"seperti ada banyak suara yang berteriak di kepala sekaligus..."*).
   - **4B (13 words):** *"Oke, aku dengerin kamu dulu. Ceritain apa yang bikin hari ini terasa berat?"* — **vastly more proportionate and natural.**
2. **Semantic Grounding & No Fabricated Symptoms (`C01` — *"Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus."*):**
   - **2B:** Fabricated unstated medical symptoms (*"dia nggak bisa tidur... apa yang bikin dia sesak napas sekarang?"*) and missed the user's internship.
   - **4B:** Kept exact attribution (*"Kiki memang sedang sakit... urusan magang internal kampus"*) without inventing symptoms.
3. **Ambiguous Pronoun Handling (`C08` — *"Dia tadi tiba-tiba ngechat aku soal jadwal besok."* with both `Bima` and `Raka`):**
   - **2B (65 words):** Rambled and speculated (*"Kalau dia maksud Raka, kemungkinan besar ini relasi kampusnya yang agak rumit..."*).
   - **4B (8 words):** *"Siapa dia, Kak? Kamu maksudnya Bima atau Raka?"* — **crisp, zero speculation.**
4. **Full Recap Including `UNKNOWN` (`C05` — *"Tadi kita bahas apa ya?"*):**
   - **4B:** Accurately reconstructed every entity role **and** explicitly stated *"tapi belum tahu alasan spesifik kenapa dia marah"* (respecting `UNKNOWN`).
5. **No Irrelevant Memory Leak (`E02` — *"Aku lagi pengen dengerin musik santai sambil istirahat."* with `Teknik Informatika` stored):**
   - **2B:** Leaked unasked assumption (*"setelah seharian coding atau belajar di kampus"*).
   - **4B:** Focused strictly on relaxing music without forcing stored education facts.

---

## 6. Evaluation B — Full CASSANDRA Application Pipeline Comparison

Both models ran through the **real CASSANDRA `InferenceEngine` + `MemoryManager` + `MemoryExtractor` + `MemoryRetriever` + `ConversationStateTracker` + `InteractionRuleEngine` + `ModelMonitor` + Native Rust PyO3 backend** using identical isolated temporary SQLite databases.

| End-to-End Subsystem Check | `Qwen3.5-2B Q4_K_M` | `Qwen3.5-4B Q4_K_M` |
|---|---|---|
| 1. Persistent Interaction Rules (exact bypass, 0 LLM calls) | **PASS** (`"siap komandan"`) | **PASS** (`"siap komandan"`) |
| 2. Person Entity & Alias Resolution (`Kirana` / `Kiki`) | **PASS** (1 canonical ID) | **PASS** (1 canonical ID) |
| 3. Cross-Session Episodic Save & Recall (Session A → B) | **PASS** | **PASS** |
| 4. Multi-Turn Semantic Roles & User Correction (Turns A–G) | Partial (omitted `sakit` & `magang` in recap; garbled word `"kerumahtanah"`) | **Substantially cleaner** (accurate attribution on Turn 1–4, omitted `"magang"` in ultra-short Turn 4 recap; inferred `"marah karena sakitnya"`) |
| 5. M5.1 ACI Greeting Proportionality | **PASS** | **PASS** (*"Hai juga! Ada yang mau cerita hari ini?"*) |
| 6. `ModelMonitor` Exact `model_id` Attribution | **PASS** (`qwen35-2b-q4-k-m`) | **PASS** (`qwen35-4b-q4-k-m`) |

> **Full-App Qualitative Takeaway:** Both models integrate cleanly with every CASSANDRA subsystem (SQLite longitudinal memory, Rust PyO3 lexical scorer, `ConversationStateTracker`, `InteractionRuleEngine`, `ModelMonitor`). On the live multi-turn semantic scenario, **2B** produced awkward/garbled phrasing (`"kerumahtanah"`, `"Kak Kiki"`) and lost key facts (`sakit`, `magang`) in the recap, whereas **4B** produced coherent, clearly attributed Indonesian turns (with minor room for prompt tightening around not inferring `"karena sakitnya"`).

---

## 7. Human Review Pack (Blinded)

Per Section 8, automated diagnostics are **never** treated as final proof of conversational superiority. A complete **40-scenario blinded human review pack** (`Response Alpha` vs `Response Beta`, independently randomized per scenario with `seed=5402026`, 1–5 scoring rubric across 6 dimensions + 5 defect flags) has been generated in:

- `docs/M5_4_CONVERSATIONAL_BENCHMARK.md`

The reveal key is hidden inside a collapsed `<details>` appendix at the bottom of that file so the user can score genuinely blinded first.

---

## 8. Known Limitations

1. **System RAM Tightness on 12 GB Windows 11:** `Qwen3.5-4B Q4_K_M` drops available host RAM to **`~1,428 MiB`** during inference (vs `~3,332 MiB` for 2B). If the user simultaneously runs heavy browser tabs + IDE + CASSANDRA 4B, Windows pagefile pressure may increase. Running 4B at `context_length=4096` (already CASSANDRA's default) is slightly lighter than `8192` while retaining ample conversation window.
2. **Inference Latency:** 4B averages **`2.14 s` per turn** (`33.1 tok/s`) compared to 2B's **`1.11 s`** (`70.1 tok/s`) and adds `+3.1 s` to startup preloading (`9.1 s` vs `6.0 s`).
3. **Minor Residual Model Quirks on 4B:**
   - Occasional mild Indonesian typos/colloquial slips (`"ngejurin"`, `"kondosinya"`, `"Senang banget sama kamu"` on `A08`).
   - On `C04` / Eval B Turn 3, 4B occasionally assumed a causal link (`"marah karena sakitnya"`) despite `"Alasan Kiki marah"` being in `UNKNOWN`.
   - On `E05` (Deep Talk), 4B used mild assistant self-framing (*"Cassandra di sini juga sering merasakan ketegangan..."*) and reached `max_new_tokens=300` mid-sentence.

---

## 9. Final Recommendation (Pending User Blinded Review)

| Selection Gate (Section 9) | Status for `Qwen3.5-4B Q4_K_M` |
|---|---|
| Conversational quality improves meaningfully | **Strong Yes** (noticeably less preachy, sharper ambiguity handling, zero fabricated medical symptoms, no garbled Indonesian like `"kerumahtanah"`) |
| Memory grounding does not regress | **PASS** (`40/40` Eval A, `6/6` pipeline compatibility, preserved `UNKNOWN` in `C05`) |
| Indonesian naturalness improves / acceptable | **PASS** (more natural and concise overall, with rare minor word quirks) |
| Multi-turn behavior remains stable | **PASS** (5/5 hardware probe + 40/40 Eval A + Eval B zero crashes) |
| Memory, Rust PyO3 & Interaction Rules intact | **PASS** (verified end-to-end + full pytest regression suite) |
| RAM & VRAM stay within safe limits | **PASS with RAM caveat** (VRAM `3.38 GB / 6 GB` very safe; RAM `1.43 GB` min free — monitor during heavy multitasking) |
| Acceptable speed for daily desktop use | **PASS** (`~33 tok/s`, `~2.1 s` avg response) |

**Decision:**
- **Current state:** Keep **`Qwen3.5-2B Q4_K_M`** as the active production model (`stable`, `active: true`) and keep **`Qwen3.5-4B Q4_K_M`** registered as **`experimental`** (`active: false`).
- **Recommendation:** **Conditionally recommended for promotion to primary model** *after* the user reviews the blinded pairs in `docs/M5_4_CONVERSATIONAL_BENCHMARK.md` and confirms that the clearer Indonesian naturalness, conciseness, and context grounding outweigh the `~1 s` extra latency and tighter 12 GB system RAM headroom. No automatic promotion was performed.
