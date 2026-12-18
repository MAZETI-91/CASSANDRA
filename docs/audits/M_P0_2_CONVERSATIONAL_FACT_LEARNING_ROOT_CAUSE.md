# CASSANDRA M-P0.2 — Conversational Fact Learning & Explicit Memory Save Root-Cause Audit

**Date:** 2026-12-15  
**Milestone:** M-P0.2 (Priority: P0)  
**Branch:** `feature/qwen35-runtime` (base commit `ffe45d6`)  
**Runtime:** Gemma 4 E4B Q4_K_M Full-VRAM (`gemma4-e4b-q4-k-m-text-fullvram`) + Tauri 2 + Python Core + SQLite  
**Status:** Root cause empirically verified from actual production traces (`data/logs/memory_pipeline_traces.jsonl`) and read-only SQLite inspection (`data/cassandra.db`).

---

## 1. Incident Summary

During live desktop usage of the installed `CASSANDRA.exe`, the owner (`user_aris`) ran the following three-turn conversation:

1. **Turn 1:** `"coba kamu itung sendiri, kukasih info kalo aku lahir di tanggal 1 September 2005"`
2. **Turn 2:** `"eh sekarang tuh tahun 2026"`
3. **Turn 3:** `"betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya"`

### Observed Failure
- Gemma replied claiming it had saved information about the owner's **university, semester, internship, and grant projects** (unrelated pre-existing memories).
- The Tauri Chat UI badge reported: `Tersimpan ke DB (2: episode, thread)`.
- Opening the Memory page showed existing Facts and Episodes, but **no structured `profile.birth_date` fact existed in `memory_items`**.

---

## 2. Empirical Forensic Evidence (Production Traces & Read-Only DB)

Inspecting `D:\Experiment Area\Project\CASSANDRA\data\logs\memory_pipeline_traces.jsonl` (`session_id = sess-cd8ddcd18f`, `active_profile_id = user_aris`, `speaker_role = owner`) and `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db` (read-only, SHA-256 `136d87c0fb477fef7f1967a73b8efdec23665cf3cc13eb4f2445c99a6c4a6af2`) captured the exact failure sequence:

| Turn | Timestamp (UTC) | `request_id` | Retrieval Selected | Write Status | Structured Facts Written | Episodes / Threads Written |
|---|---|---|---|---|---|---|
| Turn 1 (DOB statement) | `2026-12-15T09:16:38Z` | `f4438929-8c32-4442-bed6-f47b2979e698` | `education.major`, `episode 3c20be68`, `thread 586441ea` | `NO_CANDIDATE` | `created=0`, `updated=0`, `keys=[]` | `episodes=0`, `threads=0` |
| Turn 2 (Year 2026) | `2026-12-15T09:18:22Z` | `daaccc04-de3e-4eb5-baf9-97cea43d770a` | skipped (`PERSONAL_ONLY`) | `NO_CANDIDATE` | `created=0`, `updated=0`, `keys=[]` | `episodes=0`, `threads=0` |
| Turn 3 (Explicit save) | `2026-12-15T09:18:54Z` | `a9b32de3-ddae-4010-a4e7-05ae1dab2bc3` | **`episode 3c20be68`**, **`thread 586441ea`** (old 2026-12-13 UDINUS / Bengkel Koding episode!) | `PERSISTED` | `created=0`, `updated=0`, `keys=[]`, `persisted_memory_ids=[]` | **`episodes=1`**, **`threads=1`** (`["episode", "thread"]`) |

---

## 3. Five-Part Root Cause Breakdown

### Root Cause 1 — Complete Date-of-Birth Extraction Gap
- `continual_learning/memory/memory_extractor.py` had **no pattern or normalizer** for owner date-of-birth (`profile.birth_date`) or yearless birthday (`profile.birthday`) statements (`"aku lahir di tanggal 1 September 2005"`, `"tanggal lahirku ..."`, `"ulang tahunku ..."`).
- `core/person_facts.py` accepted free-text `"birthday"` phrases for third-party people without canonical ISO date parsing (`YYYY-MM-DD` vs `--MM-DD`), calendar validation, or future-date rejection.
- Consequently, Turn 1 produced `candidates_found = 0` (`NO_CANDIDATE`).

### Root Cause 2 — Missing Retrospective Explicit-Save Resolution for Structured Facts
- On Turn 3 (`"betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya"`), `detect_explicit_story_save_intent()` detected the explicit save command, **but**:
  - `process_turn()` only ran `extract_candidates(user_message)` on Turn 3 itself (`[]`), and never searched recent **USER** messages in a bounded retrospective window to recover deferred or prior structured fact candidates (`MemoryCandidate`, `PersonFact`, or deferred sensitive home address).
  - Instead, `process_turn()` fell directly into `_extract_and_persist_longitudinal()`, which concatenated recent turns into a raw `personal_story` episode (`episode 6b22c1b9`) and updated an existing thread (`thread 586441ea`).
  - Furthermore, `_EXPLICIT_NARRATIVE_STORY_CUE_RE` matched `"di sesi selanjutnya"` even when the save targeted a structured fact rather than a narrative story, forcing bogus episodic writes.
  - No ambiguity detection existed when multiple unrelated prior user turns preceded a generic `"Simpan itu ke memori."`.

### Root Cause 3 — Missing Explicit-Consent / Policy Tier Coordination
- `MemoryPolicy` had no `explicit_owner_authorization` parameter or explicit tier classification (`auto_eligible`, `awaiting_explicit_consent`, `explicitly_authorized`, `prohibited`).
- When auto-memory was paused or when an owner explicitly asked to save a previously mentioned fact (or re-confirmed consent on an already stored fact), there was no explicit consent audit event in `memory_history` and no read-back verification (`verify_facts_readback`) checking persisted IDs in SQLite before reporting success.

### Root Cause 4 — Stale Pre-Commit Memory Context Caused Gemma Hallucination on Save Confirmation
- In `core/inference.py`, `MemoryRetriever.retrieve()` ran **before** synchronous explicit-save pre-commit and retrieved the **old 2026-12-13 episode (`3c20be68`) and thread (`586441ea`)** about UDINUS / semester 5 / Bengkel Koding / grant projects into `memory_context_block`.
- After explicit save committed `episode 6b22c1b9`, `build_verified_save_guidance()` injected only generic wording (`"Cerita pengguna SUDAH tersimpan (topik: personal_story)"`) **without listing the exact facts/content actually saved**, while leaving the old university/internship episode right inside `memory_context_block`.
- Seeing `"Cerita pengguna SUDAH tersimpan"` right next to the old UDINUS/Bengkel Koding episode, Gemma faithfully synthesized a confirmation claiming it had saved Aris's university, semester, internship, and grant projects.

### Root Cause 5 — Conflated Fact vs. Episode/Thread Reporting in API & Tauri UI
- In `core/local_api_server.py`, `memory_saved_count` summed `created + updated + people + episodes + threads + sensitive` into a single undifferentiated counter, and `persisted_categories` mixed `"episode"` and `"thread"` with structured fact categories.
- In `apps/desktop-tauri/src/components/ChatView.tsx`, the badge rendered `Tersimpan ke DB (2: episode, thread)` with no separate counters for `facts_created`, `facts_updated`, `episodes_saved`, `threads_updated`, `rejected_policy_count`, or `verified_in_db`.
- As a result, saving an episode/thread looked like a successful memory save even though **zero structured facts** were persisted.

---

## 4. What Was NOT Broken (Confirmed Healthy)

- Canonical SQLite schema (`memory_items`, `memory_people`, `person_facts`, `memory_episodes`, `memory_threads`, `memory_history`, `memory_write_events`) already supported `category='profile'`, `memory_key='profile.birth_date'`, and `person_facts` — **no destructive database migration was needed**.
- `MemoryPolicy` safety boundaries for credentials, financial identifiers, NIK/KTP, clinical diagnoses, trauma, and guest/visitor write isolation remained intact and had to be preserved without weakening.
- Installed `CASSANDRA.exe` pointed directly to the active repository backend via `cassandra_launcher.json` and the canonical production DB `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db`.
