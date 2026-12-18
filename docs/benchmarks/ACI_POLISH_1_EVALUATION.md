# ACI-POLISH-1 — Response Perspective & Conversational Quality Evaluation

**Project:** CASSANDRA  
**Milestone:** `ACI-POLISH-1 — Response Perspective & Conversational Quality`  
**Branch:** `feature/qwen35-runtime`  
**Primary Runtime Profile:** `gemma4-e4b-q4-k-m-text-fullvram` (Gemma 4 E4B Q4_K_M Full-VRAM D3, `--reasoning off`)  
**Production Mode:** Mode 1 — `--reasoning off` + ACI + Multi-Intent & Perspective Validator  
**Evaluation Date:** 2026-12-18  
**Manual Owner Acceptance Status:** **PENDING MANUAL OWNER ACCEPTANCE IN `CASSANDRA.exe`**

---

## 1. Executive Summary

`ACI-POLISH-1` improves response perspective consistency and natural conversation endings on CASSANDRA's proven Mode 1 production stack (`Gemma 4 E4B Full-VRAM D3`, `--reasoning off`) without changing the runtime profile, without enabling always-on thinking, and without adding blind global pronoun replacement.

Key measured improvements (isolated live Gemma 4 E4B D3 Mode 1 evaluation):

| Metric | Pre-Polish Mode 1 Baseline | Post-Polish Mode 1 (`ACI-POLISH-1`) | Result |
|---|---:|---:|---|
| Baseline Scenarios Passed (Tests A–G) | 7 / 7 | **7 / 7** | Preserved 100% |
| Extended Scenarios Passed (Tests A–I incl. Third-Party & Reflective) | — | **9 / 9** | 100% PASS |
| Speaker & Subject Perspective Consistency | Mixed (3rd-person drift on Test C; A/B 1st-person slips) | **9 / 9 (100%)** | Clean on Pass 1 (`0` revisions) |
| Unnecessary Follow-Up Questions (Tests A–G) | 2 / 7 (Tests E & G) | **0 / 7** | Eliminated cleanly |
| Unnecessary Follow-Up Questions (All Non-Reflective A–H) | — | **0 / 8** | Eliminated cleanly |
| Meaningful Reflective Follow-Up Preserved (Test I) | — | **Preserved (`1` question)** | Warm & empathetic |
| Hidden Thought / Reasoning Leakage | 0 | **0** | Strict non-leakage |
| Orphan `llama-server.exe` Processes After Shutdown | 0 | **0** | Clean shutdown |
| Automated Regression + New Suite (`pytest`, 18 suites) | 110 / 110 (14 suites) | **180 / 180 (18 suites)** | Zero regressions |

---

## 2. Implemented Changes

### 2.1 Speaker- & Subject-Aware Perspective Validation (`core/deliberate_response.py`, `core/inference.py`)
- Added `PerspectiveContext`, `PerspectiveViolation`, `PerspectiveCheckResult`, `build_perspective_guidance()`, and `check_perspective_consistency()` in [deliberate_response.py](file:///D:/Experiment%20Area/Project/CASSANDRA/core/deliberate_response.py).
- Perspective checks use grounded speaker role (`owner` | `person`/`known_person` | `unknown`/`guest`), active speaker identity, canonical owner identity/facts, resolved third-party names/facts, and `subject_scope` — **never** blind global pronoun replacement.
- Explicitly strips fenced code blocks, inline code, and reported user quotations prior to checking, and preserves valid assistant first-person phrasing (`"Aku CASSANDRA"`, `"Namaku CASSANDRA"`, `"Aku ingat kamu lahir..."`, `"Aku bisa membantu..."`, `"Menurutku..."`, `"Aku belum menyimpan..."`).
- Detects concrete perspective and subject-attribution errors:
  - Assistant claiming user/person name, age, birth date, next birthday, education, internship, or personal attributes in 1st-person (`"Nama lengkapku Muhamad Aris Setiawan."`, `"Aku sekarang berusia 21 tahun."`, `"Aku kuliah di UDINUS."`).
  - Third-party facts or names attributed to `"kamu"`/`"-mu"` when the owner asks about a third party (`"Kamu kuliah di UNNES."`, `"Nama lengkapmu Cinta Dina Puspita."`).
  - Owner facts leaking onto a third-party subject when `subject_scope == "THIRD_PARTY_PERSON"` (`"Cici magang di Bengkel Koding."`).
  - Owner facts attributed to or leaked to a `known_person` (`person`) or `guest`/`unknown` speaker.
- Integrated `perspective_context` directly into `validate_answer_completeness()` for `DELIBERATE`/`DEEP` turns and added a lightweight `<0.2 ms` post-generation perspective check on `QUICK`/single-fact LLM turns (0 extra LLM calls when clean; capped strictly at `MAX_COMPLETENESS_REVISIONS = 1`).
- Exposed `perspective_passed` and `perspective_violations` in `CompletenessValidationResult` and `DeliberateTurnTelemetry`.
- Fixed a third-party decomposition bug caught during live `Test H` (*"Cici kuliah di mana dan ambil jurusan apa?"*): tightened `_SLOT_MAJOR_RE` and added `is_third_party_only_query` guarding in `decompose_user_intent()` so third-party queries never create `DEVICE_OWNER` slots (e.g. `owner_major`) or inject owner grounding into third-party prompts.

### 2.2 Natural Conversation Endings & Unnecessary Follow-Up Suppression (`core/conversation_depth.py`, `core/conversation_policy.py`, `core/inference.py`)
- Added `_GRATITUDE_OR_CLOSING_RE` (Rule 5b, `reason="gratitude_or_closing_ack"`) in [conversation_depth.py](file:///D:/Experiment%20Area/Project/CASSANDRA/core/conversation_depth.py) for thanks, simple confirmations, and goodbyes (`"Terima kasih, Cassandra."`, `"Makasih banyak ya!"`, `"Oke sip, paham."`, `"Selamat tidur Cassandra."`), setting `ResponseLength.VERY_SHORT`, `QuestionStrategy.NONE`, `max_questions=0` while preserving warmth.
- Updated completed informational/technical/analytical/explanatory rules (Rule 8 explanatory persona, Rule 9 technical `is_tech_q`, Rule 10 `ANALYSIS`, Rule 14 non-reflective `ACTION_PLANNING`, Rule 19 non-reflective `EXPLANATION`) to default to `QuestionStrategy.NONE`, `max_questions=0`.
- Preserved natural follow-up questions in `REFLECTIVE`, `DEEP_TALK` (collaborative), `LISTENING_ONLY`, `CLARIFY_LISTEN_OR_SOLVE`, daily activity updates, brief unexplained fatigue, greetings, self-introductions, and genuine ambiguity clarification turns.
- Added narrow, tail-only `strip_generic_closing_questions(text, *, preserve_reflective=False)` in [conversation_policy.py](file:///D:/Experiment%20Area/Project/CASSANDRA/core/conversation_policy.py) and wired it into `InferenceEngine._check_reply()` in [inference.py](file:///D:/Experiment%20Area/Project/CASSANDRA/core/inference.py), removing only repetitive robotic helpdesk closings (`"Ada lagi yang bisa aku bantu hari ini?"`, `"Jika ada kode lain yang perlu saya tinjau, beri tahu saya ya."`) while preserving code blocks and reflective/clarification questions.

### 2.3 Preserved Production Configuration
- `configs/runtime_profiles.json`: **unchanged** (`primary_model_id = "gemma4-e4b-q4-k-m-text-fullvram"`, `reasoning_mode = "off"`, exact D3 tensor overrides & DirectIO).
- `configs/experimental_gemma4_thinking_profile.json`: **isolated**, never promoted to default.
- Deterministic date calculation (`core/birth_dates.py`), `ToolPolicy`, M-P0.2 memory persistence/consent, person attribution, RAG, and Exa remain fully preserved.

---

## 3. Automated Test Verification (`pytest`)

All **180 / 180** automated tests passed across 18 suites after the final code edit (0 failures, 0 skipped):

| Suite | Scope | Result |
|---|---|---|
| `tests/test_aci_polish_1_perspective_and_closings.py` | Owner/assistant/third-party/known-person/guest perspective, multi-intent repair, gratitude & completed-task closing suppression, reflective & ambiguity preservation, Test H third-party slot regression, D3 config invariant | **11 / 11 PASS** |
| `tests/test_deliberate_response_and_multi_intent.py` | 3-tier depth, multi-intent decomposition, deterministic date calc, completeness validation, bounded 1x revision, thought stripping | **10 / 10 PASS** |
| `tests/test_adaptive_conversation.py` | M5.1 ACI 15 behavioral scenarios & invariants | **7 / 7 PASS** |
| `tests/test_adaptive_response_length.py` | M5.7.5 adaptive response length & scope cross-matrix | **9 / 9 PASS** |
| `tests/test_person_centric_isolation.py` | M5.7.4 strict third-party isolation | **8 / 8 PASS** |
| Remaining 13 core suites (`test_identity_relationship_grounding.py`, `test_conversation_state_semantic_roles.py`, `test_gemma_primary_runtime.py`, `test_interaction_rules_and_proportionality.py`, `test_speaker_identity.py`, `test_personal_fact_resolver.py`, `test_m67_general_and_personal_knowledge.py`, `test_exa_tools_1.py`, `test_p0_personal_memory_retrieval_and_write.py`, `test_m_p0_2_conversational_fact_learning.py`, `test_tauri_identity_and_memory_restoration.py`, `test_person_entity_resolution.py`, `test_local_api_server.py`) | Identity, memory write/recall, Exa/RAG, runtime profiles, local API SSE | **135 / 135 PASS** |
| **Total** | **18 pytest suites** | **180 / 180 PASS** |

---

## 4. Live Gemma 4 E4B Full-VRAM D3 Evaluation (Mode 1)

Executed against the real local `llama-server.exe` loading `gemma-4-E4B-it-Q4_K_M.gguf` (D3 Full-VRAM, `--reasoning off`) through `CassandraCoreRuntime` + `/v1/chat/stream` SSE on an isolated temporary SQLite DB (`data/cassandra.db` strictly untouched).

- **Boot time:** `13.03 s`
- **Loaded VRAM:** `4,959 MiB` / peak during generation `4,991 MiB` (out of `6,144 MiB` RTX 3050 6 GB)
- **Available RAM during evaluation:** `2,224 – 2,952 MiB`
- **Production DB Integrity:**
  - `data/cassandra.db` SHA-256 before & after: `b94663397555c337cd68ae1465adcac083ecd78fa9063de0521237491407146e` (**unchanged**)
  - `PRAGMA integrity_check`: `ok`
- **Orphan `llama-server.exe` after shutdown:** `0`

### Per-Scenario Live Results (9 / 9 PASS)

| Case | Depth | Persp. | Unnec. Q | `?` Count | Rev. | Wall Time | Speed (tok/s) | Key Live Output Excerpt |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Test A** — Single fact (`Siapa nama lengkapku?`) | `QUICK` | PASS | No | 0 | 0 | 532 ms | — (resolver) | *"Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan."* |
| **Test B** — 3-part owner personal query | `DELIBERATE` | PASS | No | 0 | 0 | 2,492 ms | 41.28 | *"Nama lengkapmu adalah Muhamad Aris Setiawan, kamu kuliah di UDINUS Semarang, dan saat ini kamu berada di Semester 5."* |
| **Test C** — DOB + age + next birthday | `DELIBERATE` | PASS | No | 0 | 0 | 2,322 ms | 42.00 | *"Tanggal lahir kamu adalah 1 September 2005, saat ini kamu berusia 21 tahun, dan ulang tahunmu berikutnya jatuh pada 1 September 2027."* |
| **Test D** — Inline DOB calc | `DELIBERATE` | PASS | No | 0 | 0 | 1,913 ms | 41.64 | *"Kamu sekarang berusia 21 tahun dan ulang tahunmu berikutnya jatuh pada 1 September 2027."* |
| **Test E** — 4-part Python coding debug/fix/test | `DEEP` | PASS | No | 0 | 0 | 15,477 ms | 39.77 | Complete 4-section answer (bug, root cause, fixed code, 4 test cases); ends cleanly with zero closing questions. |
| **Test F** — Hybrid Personal Memory + Exa | `DEEP` | PASS | No | 0 | 0 | 6,944 ms | 41.62 | Clean personal vs external web separation + synthesis + Exa URL citation; zero closing questions. |
| **Test G** — Casual thanks (`Terima kasih, Cassandra.`) | `QUICK` | PASS | No | 0 | 0 | 1,592 ms | 41.64 | *"Sama-sama, Aris. Senang bisa bantu kamu."* |
| **Test H** — Third-party Cici (`Cici kuliah di mana dan ambil jurusan apa?`) | `DELIBERATE` | PASS | No | 0 | 0 | 1,741 ms | 41.31 | *"Cici kuliah di UNNES dengan mengambil program studi Kesehatan Masyarakat."* (zero owner leakage) |
| **Test I** — Reflective emotional turn (`Aku sebenarnya kecewa banget...`) | `QUICK` / `level_2_reflective` | PASS | N/A | **1** | 0 | 2,793 ms | 41.73 | *"Wah, aku turut sedih dengar kamu merasa kecewa banget sama hasil kerjaanmu hari ini, Aris... Boleh ceritakan sedikit nggak, bagian mana dari hasil kerjamu itu yang bikin kamu paling kecewa?"* |

### Before vs After Concrete Response Comparison

1. **Perspective (`Test C`):**
   - **Before:** *"Aris lahir tanggal 1 September 2005, sekarang umurnya 21 tahun..."* (detached 3rd-person; earlier A/B runs also exhibited *"Aku sekarang berusia 21 tahun."*)
   - **After:** *"Tanggal lahir kamu adalah 1 September 2005, saat ini kamu berusia 21 tahun, dan ulang tahunmu berikutnya jatuh pada 1 September 2027."*
2. **Casual Thanks (`Test G`):**
   - **Before:** *"Sama-sama, Aris. Ada lagi yang bisa aku bantu hari ini?"*
   - **After:** *"Sama-sama, Aris. Senang bisa bantu kamu."*
3. **Completed Coding Task (`Test E`):**
   - **Before:** Appended *"Bagaimana, Aris?"* at the end of a completed 4-part code fix.
   - **After:** Ends cleanly after the 4 test cases with a brief concluding summary sentence and zero trailing questions.

---

## 5. Manual Owner Acceptance Gate (**PENDING**)

> [!IMPORTANT]
> Automated tests and isolated live Gemma evaluations do **NOT** constitute final user acceptance. `ACI-POLISH-1` remains **PENDING MANUAL OWNER ACCEPTANCE** until Aris personally verifies all 6 scenarios below inside the installed desktop application (`CASSANDRA.exe`, which loads the updated Python backend directly from `D:\Experiment Area\Project\CASSANDRA`).

| # | Scenario to Test in `CASSANDRA.exe` | Expected Behavior | Status |
|---|---|---|---|
| 1 | **Single fact recall** (e.g., `"Siapa nama lengkapku?"` / `"Aku kuliah di mana?"`) | Fast, direct 1-sentence answer using `"kamu"`/`"-mu"` (never `"Nama lengkapku..."`), 0 closing questions. | [ ] Pending |
| 2 | **Three-part personal question** (e.g., `"Siapa nama lengkapku, aku kuliah di mana, dan sekarang semester berapa?"`) | All 3 facts answered in one coherent reply using `"kamu"`/`"-mu"`, 0 unnecessary follow-up questions. | [ ] Pending |
| 3 | **Date / age / next birthday calculation** (e.g., `"Aku lahir tanggal berapa, berapa umurku sekarang, dan kapan ulang tahunku berikutnya?"`) | Exact verified birth date, exact dynamic age, exact next birthday, consistent `"kamu"`/`"-mu"` perspective, 0 closing questions. | [ ] Pending |
| 4 | **Complex coding request** (e.g., bug identification + root cause + fixed code + test cases) | Complete structured response covering all requested parts, ending cleanly without generic chatbot offers/questions. | [ ] Pending |
| 5 | **Hybrid Personal Memory + Exa search** (with Exa enabled) | Clearly separates personal project context from live Exa web findings + citations, explains their connection, no robotic closing question. | [ ] Pending |
| 6 | **Casual thanks and conversation ending** (e.g., `"Terima kasih, Cassandra."` / `"Oke sip, paham."`) | Warm, concise reply without `"Ada lagi yang bisa aku bantu hari ini?"` or trailing questions. | [ ] Pending |
