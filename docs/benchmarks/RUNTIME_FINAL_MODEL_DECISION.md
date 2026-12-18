# CASSANDRA — Provisional Runtime Model Decision (`RUNTIME-GEMMA-INTEGRATION-1`)

**Project:** CASSANDRA  
**Owner:** Aris  
**Branch:** `feature/qwen35-runtime`  
**Date (UTC):** `2026-12-14T19:28Z`  
**Decision Status:** **PROVISIONAL ENGINEERING RECOMMENDATION — AWAITING OWNER MANUAL UAT**

---

## 1. Evidence Separation Matrix

To prevent conflating engineering verification with owner sign-off, all evidence is classified into four strict tiers:

| Evidence Category | Status | Summary of Actual Findings |
|---|---|---|
| **1. Automated Test Suite** | **COMPLETED (`1,301 passed`, `0` failed)** | `1,300` full-suite tests + `9/9` dedicated integration tests (`tests/test_runtime_gemma_integration.py`) verified profile isolation, `--lazy-mode on`, single-server invariant, preflight blocking, automatic Qwen rollback, UI gating, and `ctx=4096` Exa payload compaction. |
| **2. Isolated Runtime Benchmarks** | **COMPLETED** | `Gemma 4 E4B` beat `Qwen3.5-4B` on prompt processing (`1,613` vs `895 tok/s`) and warm TTFT (`135.6` vs `229.2 ms`), tied on gen speed (`44.4` vs `45.5 tok/s`), used higher Vision VRAM (`4,337` vs `3,635 MiB`), failed 3 low-RAM startup attempts (`3.15–3.37 GiB` free), and missed `Delta=19` on `F4` at `seed=42`. `Qwen4-35B-A3B IQ2_S` is **`BLOCKED_BY_HARDWARE`**. |
| **3. Full-Stack Desktop Runtime Validation (`Stages A–F`)** | **COMPLETED (Isolated DBs + Real PySide6 / RTX 3050 / EmbeddingGemma / Exa)** | Safe switching (`Qwen ↔ Gemma Text ↔ Gemma Vision ↔ Qwen`), natural low-RAM preflight block & Qwen rollback (`4,459 < 4,500 MiB`), Indonesian ACI chat, SSE streaming (`110.9 ms` TTFT), personal memory isolation (`UDINUS` vs Cici `UNNES`/`Kesehatan Masyarakat`), local Hybrid RAG (`ORN-2026-DELTA`), live Exa (`Q1`/`Q2`/`Q3` after `_bound_tool_payload` fix), Vision (`F1–F4`), and simultaneous `PySide6 + Gemma Text + EmbeddingGemma-300M` coexistence (`962.5 MiB` free RAM, `4,141.9 MiB` LLM RSS, `348 MiB` Emb RSS, `3,161 MiB` VRAM) all succeeded cleanly with `0 MiB` VRAM on exit. |
| **4. Manual Owner Acceptance Testing (Aris)** | **`NOT COMPLETED (PENDING)`** | Zero manual checklist items are marked complete. Aris has not yet tested Gemma 4 E4B directly in daily desktop sessions (see 10-item checklist in [GEMMA4_USER_TESTING_GUIDE.md](../guides/GEMMA4_USER_TESTING_GUIDE.md)). |

---

## 2. Provisional Recommendation

### **KEEP `Qwen3.5-4B Q4_K_M` as Production Default · KEEP `Gemma 4 E4B Q4_K_M` as Optional Experimental UI Model**

1. **Why `Qwen3.5-4B Q4_K_M` Must Remain Production Default:**
   - **Predictable 12 GB RAM Margin:** Steady-state `llama-server` RSS is **`3,348 MiB`** (vs **`4,142 MiB`** for Gemma 4 E4B after lazy PLE paging — **`~794 MiB` lighter** in host RAM) and boots reliably even when Windows + browser + IDE leave only `~3.0–3.3 GiB` free RAM.
   - **Lower Multimodal VRAM Overhead:** Vision mode stays at **`3,641 MiB` VRAM** (`~2.36 GiB` free) vs **`4,291–4,337 MiB` VRAM** (`~1.71 GiB` free) for Gemma Vision, and loads faster without bundling an unused audio encoder.
   - **Proven Daily Stability:** Zero startup sensitivity, deterministic chart reasoning (`F4`), and battle-tested across M5.1–M6.7.

2. **Why `Gemma 4 E4B Q4_K_M` Is Worth Keeping Available as an Optional Experimental Profile:**
   - **Genuinely Responsive Text Mode:** Faster prompt prefill (`1.8×`), very low SSE TTFT (`110.9 ms` full-stack), slightly lower Text-only VRAM (`3,139–3,161 MiB`), warm Indonesian conversational quality under ACI, full compatibility with personal memory attribution, local Hybrid RAG coexistence, and live Exa search.
   - **Safe by Construction:** Protected by strict single-server switching, provisional RAM/VRAM preflight guards (`3,800 MiB` Text / `4,500 MiB` Vision), automatic rollback to Qwen Production on memory shortage or startup failure, and session-level default reset to Qwen on fresh launch.

---

## 3. Conditions for Finalizing the Decision

This decision becomes **FINAL** only after **Aris** completes the 10-item manual testing checklist in [GEMMA4_USER_TESTING_GUIDE.md](../guides/GEMMA4_USER_TESTING_GUIDE.md) and confirms:
1. Subjective preference for Indonesian conversational naturalness (Gemma 4 E4B vs Qwen3.5-4B) on real personal chats.
2. Whether Gemma 4 E4B's `3,800 MiB` (Text) / `4,500 MiB` (Vision) RAM preflight guards feel practical or overly restrictive during Aris's real daily multitasking workload.
3. Whether to (a) keep Qwen default + Gemma optional experimental, (b) evaluate a smaller Gemma quantization (`Q4_0` + `mmproj-Q8_0`), or (c) revisit Gemma 4 once CASSANDRA enters its dedicated Voice/Audio milestone.
