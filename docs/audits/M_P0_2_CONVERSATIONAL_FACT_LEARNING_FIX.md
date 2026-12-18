# CASSANDRA M-P0.2 — Conversational Fact Learning & Explicit Memory Save Fix Report

**Date:** 2026-12-15  
**Milestone:** M-P0.2 (Priority: P0)  
**Branch:** `feature/qwen35-runtime` (base commit `ffe45d6`)  
**Installed Binary:** `C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe` (`9,661,440` bytes, SHA-256 `1390834902ef02c2237214b2d13dff7aa54ad6742fdd4060cb440c182ebbe4cf`)  
**Production DB Status:** **Untouched** (`D:\Experiment Area\Project\CASSANDRA\data\cassandra.db`, SHA-256 `136d87c0fb477fef7f1967a73b8efdec23665cf3cc13eb4f2445c99a6c4a6af2`, `PRAGMA integrity_check = ok`). Pre-change verified backup stored at `data/backups/cassandra_pre_mp02_20261215_095311Z.db`.  
**Milestone Closure Status:** **PENDING MANUAL OWNER ACCEPTANCE** — Automated tests (221/221 + 179/179 post-fix) and live Gemma 4 E4B Full-VRAM acceptance (10/10) pass; M-P0.2 remains open until Aris personally verifies in the installed `CASSANDRA.exe`.

---

## 1. Summary of Changes by Subsystem

### A. Canonical Date-of-Birth Parsing, Validation & Dynamic Age (`core/birth_dates.py`)
- **Added `core/birth_dates.py`:**
  - `parse_birth_date(raw, reference_date=...)`: parses Indonesian month names (`Januari`–`Desember` + common abbreviations `Jan/Feb/Mar/Apr/Mei/Jun/Jul/Agu/Ags/Sep/Sept/Okt/Nov/Des`), English months, numeric `DD/MM/YYYY` or `DD-MM-YYYY`, and ISO `YYYY-MM-DD`.
  - Distinguishes **exact date of birth** (`profile.birth_date` -> `YYYY-MM-DD`, e.g. `2005-09-01`) from **yearless birthday** (`profile.birthday` -> `--MM-DD`, e.g. `--09-01`) without ever guessing a missing birth year.
  - Validates exact calendar dates (rejects `31 Februari 2005`, `30 Februari 2005`, invalid leap years) and rejects future dates or implausible years (`< 1900` or `> reference_date`).
  - `format_birth_date_id()` and `format_date_id()` render human-readable Indonesian dates (`1 September 2005` / `1 September`).
  - `calculate_age_years(iso_birth_date, on_date=...)`: computes age dynamically from stored `YYYY-MM-DD` and current runtime date; returns `None` for yearless `--MM-DD`.

### B. Owner & Third-Party DOB Extraction + Subject Attribution
- **`core/attribution.py`:** Added `lahir`, `ultah`, `ulang tahun`, `umur`, `usia` to first-person possessive patterns so owner birth-date statements resolve cleanly to `DEVICE_OWNER`.
- **`core/person_facts.py`:**
  - Added `tanggal lahir` / `tgl lahir` to `_OWN` / `_OWN_VALUES`.
  - Normalized third-party `"birthday"` facts through `parse_birth_date()` -> canonical `profile.birth_date` (`YYYY-MM-DD`) or `profile.birthday` (`--MM-DD`), rejecting invalid calendar/future dates.
  - Added `"profile.birth_date": "Tanggal Lahir"` to `PERSON_FACT_LABELS_ID` and `SINGLETON_PERSON_FACT_KEYS`.
  - Preserved strict attribution (`OWNER_STATEMENT` when Aris mentions Cici's birth date; `SELF_CLAIMED` when a visitor mentions their own; never promoted to `OWNER_CONFIRMED`).
- **`continual_learning/memory/memory_extractor.py`:**
  - Added `_BIRTH_DATE_PATTERNS` covering natural Indonesian & English phrasing (`"Aku lahir tanggal 1 September 2005"`, `"Aku lahir di tanggal ..."`, `"Tanggal lahirku ..."`, `"Aku lahir pada ..."`, `"Ulang tahunku tanggal 1 September"`, `"kukasih info kalo aku lahir di tanggal 1 September 2005"`).
  - Never extracts or stores static `profile.age` from statements like `"Umurku sekarang 21 tahun."`.
  - Added Q&A follow-up support (`asks_birth_date`) when CASSANDRA asks for a birth date and the user answers with a short date string.

### C. Policy Classification, Explicit Owner Authorization & SQLite Read-Back Verification
- **`continual_learning/memory/memory_policy.py`:**
  - Added `explicit_owner_authorization: bool = False` and `policy_tier` (`auto_eligible`, `awaiting_explicit_consent`, `explicitly_authorized`, `prohibited`) on `PolicyDecision`.
  - `profile.birth_date` and `profile.birthday` remain safe personal-local profile facts (`auto_eligible` for owner when auto-memory is active; authorized via `explicit_owner_authorization=True` when paused or explicitly re-confirmed).
  - Sensitive records (`sensitive.home_address`) remain strictly explicit-consent-only (`awaiting_explicit_consent` unless explicitly requested by owner).
  - Hard-prohibited content (passwords/API keys/tokens, financial/bank/card/NIK/KTP identifiers, clinical diagnoses, trauma, and guest/visitor persistence) remains **unconditionally blocked** even when explicit save is requested.
- **`continual_learning/memory/memory_manager.py`:**
  - Threaded `explicit_owner_authorization` through `_evaluate_candidate()`, `save_candidate()`, and `save_candidates_batch()`.
  - On explicit consent confirmation for an already-persisted duplicate fact, records `explicit_consent_confirmed` in `memory_history` and upgrades `extraction_method` to `explicit_user_save`.
  - Added `verify_facts_readback(memory_ids)` performing a fresh SQLite `SELECT` to prove every reported `verified_fact_id` actually exists as an active row before confirming persistence.

### D. Retrospective Explicit-Save Resolution, Disambiguation & Anti-Hallucination Prompt Grounding
- **`continual_learning/memory/memory_extractor.py`:**
  - Upgraded `detect_explicit_story_save_intent()` / `detect_explicit_memory_save_intent()` to recognize natural save requests (`"Simpan informasi tadi."`, `"Simpan itu ke memori."`, `"Simpan informasi tanggal lahir tadi ke memori."`, `"Tolong ingat tanggal lahirku."`, `"Jangan lupa informasi tadi di sesi berikutnya."`, `"Catat fakta tersebut secara permanen."`, `"betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya"`) while rejecting vague `"Oke, ingat ya!"` / `"Ingat ya."`.
  - Added `_resolve_retrospective_explicit_save()`:
    - Searches a bounded window (up to 6 recent substantive **USER** turns ONLY — never assistant responses or assistant calculations).
    - Applies topic/slot hints (`tanggal lahir`, `alamat rumah`, `hobi`, `domisili`, `kampus`, etc.) and known-person hints (`Cici`, `Cinta`, etc.).
    - Handles deferred sensitive home-address recovery (`_SENSITIVE_ADDRESS_EXTRACT_PATTERNS` tightened with negative lookahead so `"Simpan alamat rumah tadi ke memori."` resolves the earlier concrete address instead of matching `"tadi ke memori"`).
    - When a generic command (`"Simpan itu ke memori."`) follows `>= 2` distinct unrelated prior fact turns, returns `status="ambiguous_clarification"` with `clarification_needed=True` and a concrete disambiguation question listing the candidate facts instead of guessing or writing the wrong fact.
    - Guards inline narrative saves (`"Simpan cerita penting ini: ..."` via `has_inline_story`) so explicit inline stories bypass retrospective fact disambiguation and persist cleanly as `episode + thread` (`facts_created = 0`).
  - Tightened `_EXPLICIT_NARRATIVE_STORY_CUE_RE` so `"di sesi selanjutnya"` on a structured-fact save does not create a spurious `personal_story` episode.
  - Added structured metadata fields to `ExtractionBatchResult`: `clarification_needed`, `clarification_question`, `ambiguous_candidates`, `explicit_consent_recorded`, `retrospective_source_turn`, `verified_fact_ids`, `policy_classification`, `explicit_save_summary`.
- **`core/inference.py`:**
  - Returns deterministic clarification reply immediately when `clarification_needed=True` (zero writes, zero LLM hallucination).
  - Clears stale pre-commit `memory_context_block` on successful explicit-save turns so old unrelated episodes (e.g., 2026-12-13 UDINUS/Bengkel Koding episode) are NOT injected into the confirmation turn prompt.
  - Strengthened `build_verified_save_guidance()` to enumerate the **exact verified facts persisted** (e.g., `profile.birth_date = 2005-09-01 (1 September 2005)`) or honestly state when only an episode/thread was saved, explicitly forbidding Gemma from citing unrelated past facts.

### E. Retrieval, Dynamic Runtime Age & Honest UI Persistence Badges
- **`continual_learning/memory/personal_fact_resolver.py`:**
  - Added `BIRTH_DATE_LOOKUP` (`"Berapa tanggal lahirku?"` -> `"Tanggal lahirmu adalah 1 September 2005."`) and `AGE_CALCULATION` (`"Berapa umurku sekarang?"` -> `"Berdasarkan tanggal lahirmu (1 September 2005), umurmu saat ini 21 tahun."`) computed dynamically from stored `profile.birth_date` and runtime date.
- **`continual_learning/memory/context_assembler.py`, `continual_learning/memory/memory_retriever.py`, `core/conversation_depth.py`, `rag/knowledge_router.py`:**
  - Added intent classification and attribute-aware retrieval for `profile.birth_date` / `profile.birthday` / age queries across both `DEVICE_OWNER` and `THIRD_PARTY_PERSON`.
  - Injected formatted date + dynamic runtime age annotation (`1 September 2005 — umur saat ini 21 tahun per 15 Desember 2026`) into prompt blocks so live Gemma LLM answers (non-resolver path) also compute age accurately without stale stored ages.
- **`core/local_api_server.py`:**
  - Separated structured fact persistence counts (`facts_created`, `facts_updated`, `sensitive_saved`) from episodic persistence (`episodes_saved`, `threads_updated`) across both SSE `memory_write` events and `done.memory_write_trace`.
  - Added `rejected_policy_count`, `failed_count`, `verified_fact_ids`, `verified_in_db`, `explicit_save_requested`, `explicit_consent_recorded`, `clarification_needed`, and `policy_classification`.
- **`apps/desktop-tauri/src/types.ts` & `apps/desktop-tauri/src/components/ChatView.tsx`:**
  - Replaced the conflated `Tersimpan ke DB (N: ...)` badge with distinct honest status pills:
    - `N fakta tersimpan` / `N fakta diperbarui`
    - `N data sensitif tersimpan`
    - `N episode tersimpan` / `Thread diperbarui`
    - `N fakta terverifikasi di DB` (for verified explicit consent on existing facts)
    - `Tidak ada fakta baru` / `Ditolak kebijakan privasi` / `Gagal menyimpan`

---

## 2. Database Impact

- **Schema migrations:** **None (0 destructive changes).** All new behavior reuses the canonical tables (`memory_items`, `person_facts`, `memory_history`, `memory_episodes`, `memory_threads`, `memory_write_events`) in `data/cassandra.db`.
- **Production DB safety:** Verified byte-identical before and after all tests & live runs (`SHA-256 = 136d87c0fb477fef7f1967a73b8efdec23665cf3cc13eb4f2445c99a6c4a6af2`, `PRAGMA integrity_check = ok`).
- **Pre-M-P0.2 backup:** `D:\Experiment Area\Project\CASSANDRA\data\backups\cassandra_pre_mp02_20261215_095311Z.db` (`PRAGMA integrity_check = ok`).

---

## 3. Standalone Desktop Binary Rebuild & Parity

- Frontend TypeScript + Vite build (`npm.cmd run build`): **0 errors** (`dist/assets/index-Pxu0JOjt.js`).
- Tauri 2 Rust release build (`cargo build --release --offline --features custom-protocol`): **0 errors** (`2m 34s`).
- Packaged and installed via `scripts/package_standalone_windows.py desktop`.
- Verified byte-identical across all three binary paths:
  - `C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe`
  - `D:\Experiment Area\Project\CASSANDRA\dist\windows\CASSANDRA\CASSANDRA.exe`
  - `D:\Experiment Area\Project\CASSANDRA\apps\desktop-tauri\src-tauri\target\release\cassandra-desktop.exe`
  - Size: `9,661,440` bytes | SHA-256: `1390834902ef02c2237214b2d13dff7aa54ad6742fdd4060cb440c182ebbe4cf`
- Because `cassandra_launcher.json` launches the Python backend directly from `D:\Experiment Area\Project\CASSANDRA\.venv\Scripts\python.exe`, the subsequent inline-story Python guard fix in `continual_learning/memory/memory_extractor.py` is active immediately in the installed app.

---

## 4. Automated Test Verification Summary

| Suite | Tests | Result | Notes |
|---|---:|---|---|
| `tests/test_m_p0_2_conversational_fact_learning.py` (Mandatory Tests A–I) | 9 | **9/9 PASS** | Covers DOB/yearless/invalid/future dates, paused & active retrospective save, Aris's exact 3-turn sequence with old UDINUS episode, deferred sensitive address, dynamic age across 3 reference dates, Cici `OWNER_STATEMENT` vs `SELF_CLAIMED`, ambiguous clarification + targeted follow-up, strict fact vs episode separation (including inline story after 2 unrelated facts), cold restart, guest isolation |
| Core memory regression batch (`test_m_p0_2` + `test_episodic_memory_reliability` + `test_multifact_batch_memory` + `test_p0_personal_memory_retrieval_and_write` + `test_person_facts` + `test_longitudinal_memory`) | 179 | **179/179 PASS** (`86.20s`) | Re-run after final inline-story guard edit |
| Broader 11-suite P0/retrieval/identity/Tauri regression run | 221 | **221/221 PASS** | Zero regressions across retrieval precision, subject isolation, M6.7 routing, identity restoration, and local API |
