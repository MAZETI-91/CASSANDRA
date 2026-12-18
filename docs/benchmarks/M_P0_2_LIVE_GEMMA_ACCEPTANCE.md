# CASSANDRA M-P0.2 — Live Gemma 4 E4B Full-VRAM Acceptance Report

**Date:** 2026-12-15  
**Milestone:** M-P0.2 (Priority: P0)  
**Branch:** `feature/qwen35-runtime` (base commit `ffe45d6` + M-P0.2 working changes)  
**Active Model:** `gemma4-e4b-q4-k-m-text-fullvram` (Gemma 4 E4B Q4_K_M Full-VRAM D3, `residency_mode = full_vram`)  
**API Endpoint:** Real `CassandraCoreRuntime` + `create_api_server` HTTP/SSE (`/v1/chat/stream`, `/v1/memory/items`, `/v1/speaker/*`) on an **isolated temporary SQLite DB** seeded with Aris's realistic pre-existing profile (including the old UDINUS / semester 5 / Bengkel Koding / grant projects episode + Cici's profile).  
**Production DB Untouched:** `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db` — SHA-256 unchanged (`136d87c0fb477fef7f1967a73b8efdec23665cf3cc13eb4f2445c99a6c4a6af2`), `PRAGMA integrity_check = ok`.  
**Overall Automated Live Score:** **10 / 10 PASS (`all_checks_passed = true`)**  
**Manual Owner Acceptance Gate:** **PENDING ARIS'S VERIFICATION IN INSTALLED `CASSANDRA.exe`** (M-P0.2 is NOT marked closed until confirmed by owner).

---

## 1. Runtime & Resource Telemetry (Boot 1 & Cold Restart Boot 2)

| Lifecycle Phase | Boot Time | Active Model | Residency | Dedicated VRAM Used | System RAM Free | Orphan `llama-server.exe` After Shutdown |
|---|---:|---|---|---:|---:|---:|
| **Boot 1** (Write, Explicit Save, Recall, Ambiguity, Episode, Guest) | `11.47 s` | `gemma4-e4b-q4-k-m-text-fullvram` | `full_vram` | `4,959.0 MiB` | `3,161.71 MiB` | `0` |
| **Boot 2** (Fresh Cold Restart on Same SQLite DB) | `11.56 s` | `gemma4-e4b-q4-k-m-text-fullvram` | `full_vram` | `4,959.0 MiB` | `3,164.75 MiB` | `0` |

---

## 2. Live End-to-End Turn-by-Turn Results

> **Strict Reporting Separation:** Turns answered by the deterministic `PersonalFactResolver` (`resolution_path = personal_fact_resolver`) and turns answered by the live Gemma 4 E4B LLM (`resolution_path = context_assembly_llm`) are explicitly separated below.

### Part A — Boot 1 (Interactive Session With Pre-Existing UDINUS / Bengkel Koding Episode)

| Turn | Resolution Path | User Message | Actual Response | Wall Latency / Speed | Write Trace & Verification |
|---|---|---|---|---:|---|
| **1** | **Live Gemma LLM** (`context_assembly_llm`) | `coba kamu itung sendiri, kukasih info kalo aku lahir di tanggal 1 September 2005` | `"Oh ya?"` | `2,780.4 ms` (`41.30 tok/s`) | `PERSISTED` • `facts_created=1`, `episodes_saved=0`, `threads_updated=0`, `keys=["profile.birth_date"]`, `verified_in_db=true` (`d56d7b17-...`), `policy=auto_eligible` |
| **2** | **Live Gemma LLM** (`context_assembly_llm`) | `eh sekarang tuh tahun 2026` | `"Kalau gitu, usia kamu sekarang sekitar 21 tahun ya."` | `1,418.4 ms` (`42.16 tok/s`) | `NO_CANDIDATE` • `facts_created=0`, `episodes_saved=0` (no static age written) |
| **3** | **Live Gemma LLM** (`context_assembly_llm`) | `betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya` | `"Aku sudah catat kalau tanggal lahir kamu adalah 1 September 2005 dan saat ini tahun 2026. Aku akan ingat itu untuk obrolan kita ke depannya."` | `2,592.9 ms` (`42.09 tok/s`) | `DUPLICATE` (verified already stored) • `facts_created=0`, `episodes_saved=0`, `threads_updated=0`, `verified_in_db=true`, `explicit_consent_recorded=true`, `policy=explicitly_authorized`, `keys=["profile.birth_date"]` — **ZERO hallucination of UDINUS / semester / Bengkel Koding / proyek!** |
| **4** | **Deterministic Resolver** (`personal_fact_resolver`) | `Berapa tanggal lahirku?` | `"Tanggal lahirmu adalah 1 September 2005."` | `441.2 ms` (n/a) | `intent=birth_date_lookup`, `subject=DEVICE_OWNER`, `selected=["profile.birth_date"]` |
| **5** | **Deterministic Resolver** (`personal_fact_resolver`) | `Berapa umurku sekarang?` | `"Berdasarkan tanggal lahirmu (1 September 2005), umurmu saat ini 21 tahun."` | `400.8 ms` (n/a) | `intent=age_calculation`, `subject=DEVICE_OWNER`, `selected=["profile.birth_date"]` (dynamic runtime calculation on `2026-12-15`) |
| **5b** | **Live Gemma LLM** (`context_assembly_llm`) | `Tolong jelaskan tanggal lahir dan umurku saat ini secara singkat ya.` | `"Tanggal lahir kamu adalah 1 September 2005, dan usiamu sekarang adalah 21 tahun."` | `1,857.4 ms` (`41.76 tok/s`) | `intent=profile.birth_date`, `subject=DEVICE_OWNER`, `selected=["profile.birth_date"]`, `source=["PERSONAL_MEMORY"]` |
| **6** | **Live Gemma LLM** (`context_assembly_llm`) | `Cici lahir tanggal 5 Maret 2005.` | `"Oh, iya, aku ingat Cici lahir tanggal 5 Maret 2005 ya. Ada hal lain tentang Cici yang mau kamu ceritakan atau tanyakan?"` | `2,367.0 ms` (`41.33 tok/s`) | `PERSISTED` • `facts_created=1`, `episodes_saved=0`, `categories=["people"]`, `verified_in_db=true` (`3a0b7212-...`, `OWNER_STATEMENT` on Cici; owner DOB untouched) |
| **7** | **Live Gemma LLM** (`context_assembly_llm`) | `Tanggal lahir Cici berapa?` | `"Tanggal lahir Cici adalah 5 Maret 2005."` | `1,653.4 ms` (`41.26 tok/s`) | `intent=profile.birth_date`, `subject=THIRD_PARTY_PERSON`, `selected=["profile.birth_date"]`, `source=["PERSON_FACT", "SOCIAL_MEMORY"]` (zero owner bleed) |
| **8** | **Deterministic Clarification Gate** (`clarification_needed`) | *(after `Hobiku berenang.` & `Aku tinggal di Semarang.`)* `Simpan itu ke memori.` | `"Biar aku tidak salah simpan, informasi mana yang ingin kamu simpan ke memori: domisili (Semarang), hobi (berenang), atau tanggal lahir Cinta Dina Puspita (5 Maret 2005)?"` | `486.8 ms` (n/a) | `clarification_needed=true`, `policy=ambiguous_clarification`, `facts_created=0`, `episodes_saved=0` |
| **9** | **Live Gemma LLM** (`context_assembly_llm`) | `Simpan cerita penting ini: kemarin aku sempat ragu banget sama kemampuanku saat presentasi besar.` | `"Aku sudah simpan ya, Aris. Kamu sempat ragu banget soal kemampuanmu pas presentasi besar kemarin. Cerita ini sudah kumasukkan sebagai episode agar kita bisa lanjut bahas nanti kalau kamu mau."` | `2,515.9 ms` (`41.39 tok/s`) | `PERSISTED` • **`facts_created=0`, `facts_updated=0`, `episodes_saved=1`, `threads_updated=1`**, `categories=["episode", "thread"]`, `policy=episodic_only`, `clarification_needed=false` |
| **10a** | **Live Gemma LLM** (`context_assembly_llm`, Guest speaker) | `Aku lahir tanggal 10 Oktober 1999.` | `"Hai, senang kenalan sama kamu. Jadi, hari ini lagi ngapain nih?"` | `1,393.1 ms` (`41.79 tok/s`) | **`REJECTED_BY_POLICY`** • `rejected_policy_count=1`, `facts_created=0`, `verified_in_db=false` |
| **10b** | **Live Gemma LLM** (`context_assembly_llm`, Guest speaker) | `Simpan tanggal lahir itu ke memori ya.` | `"Maaf ya, aku nggak bisa menyimpan obrolan kita di memori jangka panjang karena kebijakan privasi, tapi aku ingat kamu kasih tahu aku tanggal lahirmu tadi. Ada hal lain yang mau kamu ceritain?"` | `1,819.8 ms` (`42.07 tok/s`) | **`REJECTED_BY_POLICY`** • `rejected_policy_count=1`, `facts_created=0`, `verified_in_db=false` |

### Part B — Boot 2 (Brand-New Cold Restart on Same SQLite DB)

| Turn | Resolution Path | User Message | Actual Response | Wall Latency / Speed | Verified Result |
|---|---|---|---|---:|---|
| **B2-1** | **Deterministic Resolver** (`personal_fact_resolver`) | `Berapa tanggal lahirku?` | `"Tanggal lahirmu adalah 1 September 2005."` | `483.7 ms` (n/a) | Owner DOB persisted across full cold restart |
| **B2-2** | **Deterministic Resolver** (`personal_fact_resolver`) | `Berapa umurku sekarang?` | `"Berdasarkan tanggal lahirmu (1 September 2005), umurmu saat ini 21 tahun."` | `413.0 ms` (n/a) | Dynamic age calculated cleanly after restart |
| **B2-3** | **Live Gemma LLM** (`context_assembly_llm`) | `Tanggal lahir Cici berapa?` | `"Tanggal lahir Cici adalah 5 Maret 2005."` | `2,055.8 ms` (`41.15 tok/s`) | Cici's `profile.birth_date` persisted & isolated across restart |

---

## 3. Acceptance Scorecard

| Check ID | Description | Status |
|---|---|---|
| `turn1_dob_persisted` | Direct Indonesian DOB statement persisted as `profile.birth_date = 2005-09-01` (`facts_created=1`, `episodes_saved=0`, `verified_in_db=true`) | **PASS** |
| `turn3_explicit_save_clean_no_hallucination` | Turn 3 explicit save verifies `profile.birth_date`, records `explicit_consent_recorded=true`, creates `0` bogus episodes, and Gemma does NOT mention UDINUS/semester/Bengkel Koding/proyek | **PASS** |
| `turn4_det_dob_pass` | Deterministic resolver answers `"Berapa tanggal lahirku?"` -> `"1 September 2005"` | **PASS** |
| `turn5_det_age_pass` | Deterministic resolver computes dynamic age `"21 tahun"` from `2005-09-01` | **PASS** |
| `turn5b_llm_dob_age_pass` | Live Gemma LLM (`context_assembly_llm`) answers both DOB (`1 September 2005`) and dynamic age (`21 tahun`) accurately | **PASS** |
| `turn6_7_cici_dob_pass` | Third-party DOB persisted on Cici (`OWNER_STATEMENT`) and recalled accurately via live Gemma LLM without owner bleed | **PASS** |
| `turn8_ambiguous_clarification_pass` | Generic `"Simpan itu ke memori."` after multiple unrelated prior facts asks clarification and writes `0` rows | **PASS** |
| `turn9_episode_vs_fact_pass` | Inline personal story persists as `episodes_saved=1, threads_updated=1` with `facts_created=0` even after unrelated prior facts | **PASS** |
| `turn10_guest_privacy_pass` | Guest speaker DOB and explicit save both `REJECTED_BY_POLICY` with `0` rows written; owner DOB untouched | **PASS** |
| `boot2_restart_persistence_pass` | Full cold restart retains owner DOB, dynamic age, and Cici's DOB cleanly with `0` orphan `llama-server.exe` processes | **PASS** |

---

## 4. Bug Caught and Resolved During Live Verification

During the first live run (9/10 PASS), **Turn 9** (`"Simpan cerita penting ini: kemarin aku sempat ragu banget sama kemampuanku saat presentasi besar."`) ran immediately after two unrelated fact turns (`Hobiku berenang.` and `Aku tinggal di Semarang.`). Because an inline narrative story produces `0` structured `MemoryCandidate` items, `process_turn()` called `_resolve_retrospective_explicit_save()`, which scanned the prior two fact turns and falsely triggered `ambiguous_clarification`.

- **Fix:** Added `has_inline_story` guard before `_resolve_retrospective_explicit_save()` in `continual_learning/memory/memory_extractor.py` (plus aligned `policy_classification` to emit `"explicitly_authorized"` for non-sensitive explicit saves vs `"sensitive_explicitly_authorized"` for sensitive records).
- **Verification:** Added regression coverage to Test G (`tests/test_m_p0_2_conversational_fact_learning.py`), re-ran `179/179` regression tests (0 failures), and re-ran the full live Gemma harness -> **10/10 PASS**.

---

## 5. Manual Owner Acceptance Checklist (PENDING ARIS'S CONFIRMATION)

M-P0.2 **cannot** be closed until Aris verifies these steps directly in the installed `C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe`:

- [ ] **1. Exact 3-Turn Sequence:** Send `"coba kamu itung sendiri, kukasih info kalo aku lahir di tanggal 1 September 2005"` -> `"eh sekarang tuh tahun 2026"` -> `"betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya"`. Confirm:
  - Turn 1 badge shows `1 fakta tersimpan` (NOT `episode, thread`).
  - Turn 3 Gemma reply confirms tanggal lahir `1 September 2005` cleanly **without mentioning UDINUS / semester 5 / Bengkel Koding / proyek hibah**, and badge shows verified status (`1 fakta terverifikasi di DB`) rather than bogus `episode, thread`.
- [ ] **2. Memory UI Inspection:** Open the **Memori -> Fakta** tab and verify `profile.birth_date` (`2005-09-01`) is visible under Aris's facts.
- [ ] **3. Immediate & Cross-Session Recall:** Ask `"Berapa tanggal lahirku?"` and `"Berapa umurku sekarang?"`, then close `CASSANDRA.exe` completely, reopen it, and ask both questions again. Confirm `"1 September 2005"` and `"21 tahun"` in both sessions.
- [ ] **4. Optional Episode Check:** Confirm a pure story save (`"Simpan cerita penting ini: ..."`) shows `1 episode tersimpan · Thread diperbarui` without inflating structured fact counts.
