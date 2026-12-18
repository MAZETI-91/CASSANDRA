# CASSANDRA — Multi-Intent & Answer Completeness Test Report

**Date:** 2026-12-18  
**Suite:** `tests/test_deliberate_response_and_multi_intent.py` + 13 existing cross-cutting regression suites  
**Environment:** Windows 11, Python `3.13.17`, isolated temporary SQLite databases (production `data/cassandra.db` untouched).  
**Overall Automated Result:** **110 / 110 PASSED (`0` failures)** across 14 test suites.

---

## 1. Mandatory Tests A–H Results (`tests/test_deliberate_response_and_multi_intent.py`)

| Test | Scenario | Expected Depth & Slots | Verified Assertions | Status |
|---|---|---|---|---|
| **Date Utils** | `2026-12-18` with DOB `2005-09-01` + before/on birthday + leap day + unavailable clock | Deterministic `BirthDateSchedule` | `age=21`, `next_birthday=1 September 2027`, `age_at_next=22`, `passed=True`; `2026-08-31` -> `age=20, next=2026-09-01`; `2004-02-29` -> `2027-02-28`; unavailable clock communicates uncertainty | **PASS** |
| **Test A** | `"Siapa nama lengkapku?"` | `QUICK` (1 slot) | Resolved via `PersonalFactResolver` (`"Muhamad Aris Setiawan"`), `0` LLM calls, `0` revisions, `0` memory writes, real `Menjawab` SSE status | **PASS** |
| **Test B** | `"Siapa nama lengkapku, aku kuliah di mana, dan sekarang semester berapa?"` | `DELIBERATE` (3 slots: `owner_full_name`, `owner_university`, `owner_semester`) | Not hijacked by single-slot resolver; all 3 verified facts injected into prompt & validated in reply; real 5 SSE phases emitted; `0` memory writes | **PASS** |
| **Test C** | `"Aku lahir tanggal berapa, berapa umurku sekarang, dan kapan ulang tahunku berikutnya?"` | `DELIBERATE` (3 slots: `birth_date`, `current_age`, `next_birthday`) | Deterministic calculation injected & verified (`1 September 2005`, `21 tahun`, `1 September 2027`); SQLite confirmed `0` static `profile.age` rows | **PASS** |
| **Test D** | `"Aku lahir tanggal 1 September 2005. Berapa umurku dan kapan ulang tahunku berikutnya?"` | `DELIBERATE` (2 slots: `current_age`, `next_birthday`) | Works deterministically using actual runtime date even with **zero** prior DOB in SQLite (`date_calculation_used=True`) | **PASS** |
| **Test E** | `"Temukan bug ini, jelaskan penyebabnya, perbaiki, dan berikan contoh test..."` | `DEEP` (4 slots: `bug_identification`, `root_cause`, `fixed_code`, `test_example`) | All 4 deliverables validated; generous token budget (`>= 1,024`) preserved without truncation | **PASS** |
| **Test F** | `"Gunakan apa yang kamu ingat tentang proyekku untuk mencari perkembangan terbaru topik tersebut dan jelaskan hubungannya."` | `DEEP` (3 slots: `personal_topic_context`, `external_research`, `synthesis_relationship`) | Personal memory + controlled Exa search executed; `source_classes` contains both `PERSONAL_MEMORY` and `EXTERNAL_WEB`; URL citation preserved | **PASS** |
| **Test G** | `"Terima kasih, Cassandra."` | `QUICK` (0 required slots) | `enable_thinking=False`, `max_new_tokens <= 128`, `revision_count=0`, `Memeriksa kelengkapan` NOT triggered (zero overthinking) | **PASS** |
| **Test H** | Incomplete-answer regression (first draft intentionally omits university & semester) | `DELIBERATE` (3 slots) | Validator detected exact missing slots (`owner_university`, `owner_semester`), triggered **exactly 1 controlled revision** (`len(captured_requests)==2`, `revision_count==1`), revision prompt included `REVISI TERKONTROL (1x)` + exact missing facts, final `validation_passed=True` | **PASS** |
| **Safety / Thought / Guest** | Gemma `<\|channel>thought` stripping, isolated thinking profile, guest multi-intent query | Non-leakage + privacy | Zero `<\|channel>thought` leakage; primary D3 stays `--reasoning off`; isolated thinking profile renders `--reasoning auto --reasoning-format deepseek --reasoning-budget 512`; guest gets `0` owner facts | **PASS** |

---

## 2. Full Cross-Cutting Regression Suites (Zero Regressions)

| Test Suite | Scope | Result |
|---|---|---|
| `tests/test_deliberate_response_and_multi_intent.py` | Mandatory Tests A–H + date utils + non-leakage + guest privacy | **10 / 10 PASS** |
| `tests/test_m_p0_2_conversational_fact_learning.py` | M-P0.2 DOB learning, retrospective explicit save, disambiguation, UI counts | **PASS** |
| `tests/test_p0_personal_memory_retrieval_and_write.py` | P0 personal memory retrieval, person facts, write verification | **PASS** |
| `tests/test_m67_general_and_personal_knowledge.py` | M6.7 Personal vs External vs Hybrid knowledge routing | **PASS** |
| `tests/test_exa_tools_1.py` | Exa tool schema, DPAPI vault, sanitizer, ToolPolicy | **PASS** |
| `tests/test_m65_agentic_rag.py` | Single Agentic RAG orchestration & source attribution | **PASS** |
| `tests/test_personal_fact_resolver.py` | Single-slot deterministic owner/assistant identity lookup | **PASS** |
| `tests/test_adaptive_conversation.py` | M5.1 Adaptive Conversation Intelligence depth & listen-before-advising | **PASS** |
| `tests/test_adaptive_response_length.py` | M5.7.5 Adaptive response length & user overrides | **PASS** |
| `tests/test_gemma_primary_runtime.py` | Milestone 1 Gemma Full-VRAM D3 primary & Qwen fallback integrity | **PASS** |
| `tests/test_tauri_identity_and_memory_restoration.py` | Tauri 2 speaker identity, attribution & People CRUD | **PASS** |
| `tests/test_safety.py` | Non-clinical safety guard & post-output checks | **PASS** |
| `tests/test_retrieval_precision_grounding.py` | M5.7 retrieval precision & sensitive memory filtering | **PASS** |
| `tests/test_person_centric_isolation.py` | M5.7.4 strict owner vs third-party subject isolation | **PASS** |
| **Total Combined** | **14 suites** | **110 / 110 PASS (0 failures)** |

---

## 3. Bugs Caught & Fixed During Verification

1. **Exhausted GPU Slot Context Manager on Controlled Revision (`core/inference.py`):**
   `self._gpu_gate.interactive_slot()` returns a single-use `@contextmanager` generator; re-entering the same object for the controlled revision threw `'_GeneratorContextManager' object has no attribute 'args'`. Fixed via `_open_gpu_slot()` factory creating a fresh context manager per LLM call.
2. **Multi-Slot Source Class Reporting (`core/inference.py`):**
   When Test F resolved personal context via `multi_slot_fact_lookup`, `source_classes_active` previously checked only `retrieved_memory_ids`, omitting `"PERSONAL_MEMORY"`. Fixed to include `"PERSONAL_MEMORY"` whenever verified multi-slot facts or deterministic birth-date records participate in grounding.
3. **Isolated Profile Placement (`configs/experimental_gemma4_thinking_profile.json`):**
   Moved the experimental thinking profile to its own isolated config file matching `configs/experimental_gemma4_full_vram_profile.json`, keeping `configs/runtime_profiles.json` and Milestone 1's exact 4-profile ordering 100% preserved.
