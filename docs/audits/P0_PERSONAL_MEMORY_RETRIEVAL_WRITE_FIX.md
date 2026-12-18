# CASSANDRA P0 — Personal Memory Retrieval & Automatic Persistence Fix Report

**Project:** CASSANDRA  
**Branch:** `feature/qwen35-runtime`  
**Date:** 2026-12-15  
**Companion Audit Report:** `docs/audits/P0_PERSONAL_MEMORY_RETRIEVAL_WRITE_ROOT_CAUSE.md`  
**Live Gemma Benchmark Report:** `docs/benchmarks/P0_PERSONAL_MEMORY_LIVE_GEMMA_ACCEPTANCE.md`

---

## 1. Summary of Implemented Fixes

All fixes were applied non-destructively while keeping `data/cassandra.db` schema untouched, keeping **Gemma 4 E4B Q4_K_M Full-VRAM Text** as primary LLM, keeping `SpeakerSessionService` and owner/visitor/guest isolation intact, and keeping the Tauri 2 single companion session & Floating Bubble architecture intact.

### A. Read Path & Context Assembly Restoration (P0-A)

| File | Function / Symbol | Fix Applied |
|---|---|---|
| `core/conversation_depth.py` | `_DIRECT_FACT_PERSONAL_RE`, `_PERSON_STORY_OR_SUMMARY_RE` | Added `-ku/-mu/-nya` suffix support for `nama lengkap`, `nama panggilan`, `hobi`, `jurusan/prodi/program studi`, `kampus/universitas`, `pekerjaan/domisili/asal`, and `"apa yang pernah aku ceritakan tentang ..."`, preventing personal lookups from falling through to `memory_relevance_allowed = False`. |
| `continual_learning/memory/context_assembler.py` | `_FIRST_PERSON_EXPLICIT_RE`, `_SPECIFIC_ATTRIBUTE_RULES`, `_PERSON_PROFILE_RECALL_RE`, `_PERSON_STORY_EXPLICIT_RE`, `analyze_query_intent` | Fixed trailing `\b` bug so `nama lengkapku/nya` matches `profile.full_name` and `has_first_person = True`. Scoped `"Apa yang pernah aku ceritakan tentang <person>?"` to `SubjectScope.THIRD_PARTY_PERSON` (instead of `BOTH`) so unrelated Device Owner episodes are never injected into person-focused recall. |
| `continual_learning/memory/memory_retriever.py` | `_FULL_NAME_QUERY_RE`, `_CATEGORY_HINTS`, `_KEY_INTENT_BOOSTS`, `format_memory_fact_line`, `_assemble_longitudinal_context`, `retrieve` | Fixed `_FULL_NAME_QUERY_RE` trailing `\b` bug (stopped `full_name_suppressed` on owner full-name queries). Added `profile.full_name` satisfaction check against `PersonRecord.canonical_name` on `THIRD_PARTY_PERSON` queries — eliminating the contradictory `CATATAN FAKTA TIDAK TERSEDIA` injection on `"Siapa nama lengkap Cici?"`. Added explicit `[PERSONAL_MEMORY]`, `[PERSON_FACT]`, and `[SOCIAL_MEMORY]` tags with subject, provenance, confidence, and verification metadata. |
| `continual_learning/memory/personal_fact_resolver.py` | `_FULL_NAME_LOOKUP_PATTERNS`, `resolve` | Expanded Indonesian full-name lookup variations (`nama lengkapku apa`, `kamu tahu nggak nama lengkapku`, etc.) and added safe fallback to `active_profile.full_name` when populated. |
| `rag/knowledge_router.py` | `KnowledgeSourceClass`, `_PERSONAL_SELF_RE` | Extended source taxonomy to 6 explicit classes (`PERSONAL_MEMORY`, `PERSON_FACT`, `SOCIAL_MEMORY`, `LOCAL_KNOWLEDGE`, `EXTERNAL_WEB`, `MODEL_KNOWLEDGE`) and added `lengkapku`, `panggilanku`, `domisiliku`, `peranku`, etc. to `_PERSONAL_SELF_RE`. |
| `core/prompt_manager.py` | `build_system_message` | Added `[KELAS SUMBER: PERSONAL_MEMORY | PERSON_FACT | SOCIAL_MEMORY]` header while preserving `[SUMBER: PERSONAL_MEMORY]` compatibility and strict identity/subject boundaries. |
| `core/inference.py` | `_run_llama_cpp_locked`, `generate_reply` | Ensured `PERSONAL_ONLY` personal/person recall queries are not vetoed by casual depth heuristics. Emitted strictly privacy-safe `memory_retrieval_trace` metadata (request ID, `active_profile_id`, `authorized_scope`, `retrieval_executed`, `resolution_path`, `detected_intent`, `query_scope`, `subject_scope`, `candidate_count`, `selected_fact_ids`, `selected_fact_keys`, `selected_subject_ids`, `source_classes`, `missing_requested_fact`, `context_included`, `prompt_included`, `exclusion_reasons`) on both deterministic and LLM paths. |

### B. Write Path, Automatic Persistence & Privacy-Safe Diagnostics (P0-B)

| File | Function / Symbol | Fix Applied |
|---|---|---|
| `core/attribution.py` | `_FIRST_PERSON_POSSESSIVE_ATTR_RE`, `_FIRST_PERSON_POSSESSIVE_CLAUSE_RE`, `find_named_subject`, `find_clause_subject` | Prevented capitalized first-person possessive nouns (`Hobiku`, `Kampusku`, `Jurusanku`, `Domisiliku`, `Pekerjaanku`, etc.) from being misclassified as third-party person names (`is_speaker=False`), restoring `profile.hobbies` and similar owner-fact extractions. |
| `core/person_facts.py` | `_IMPLICIT_STUDY_MAJOR_AFTER_PLACE_RE`, `read_facts` | Added safe context-aware implicit major extraction immediately following a `study_place` clause for the same subject (`"Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat."` -> both `education.institution=UNNES` and `education.major=Kesehatan Masyarakat`). |
| `core/person_names.py` & `continual_learning/memory/person_extractor.py` | `_grammar.full_name_of`, `_read_full_names`, `read_name_statements`, `PersonExtractor._read` | Enabled explicit full-name definitions for unregistered aliases (`"Nama lengkap Cici adalah Cinta Dina Puspita."`) to create a grounded `PersonRecord` with `canonical_name="Cinta Dina Puspita"` and nickname `"Cici"`, while guarding owner names (`own_names`) from ever creating third-party records. |
| `continual_learning/memory/memory_extractor.py` | `_SENTENCE_LOOKUP_COMMAND_RE`, `_NAME_LOOKUP_COMMAND_RE`, `_NAME_BLACKLIST`, `_FIRST_PERSON_UTTERANCE_RE`, `_EDUCATION_MAJOR_ONLY_PATTERNS`, `_extract_qa_followup`, `process_turn` | (1) Fixed `"Aku kuliah di UDINUS jurusan Teknik Informatika."` to extract BOTH `education.institution` and `education.major`. (2) Added sentence-level & clause-level lookup-command guards so imperative queries like `"Tolong jelaskan nama lengkapku, kampusku, dan jurusanku secara singkat ya."` NEVER corrupt stored facts. (3) Added strictly scoped Q&A follow-up extraction (`previous_assistant_message` + prior user question when assistant stated missing info) so concise replies to CASSANDRA's questions (e.g. `"Semarang"`, `"Muhamad Aris Setiawan"`, `"Cinta Dina Puspita"`) automatically persist to SQLite without ever hijacking non-asking declarative remarks. |
| `core/speaker_identity.py` | `read_identity_claim` | Guarded imperative lookup commands (`jelaskan`, `sebutkan`, `ceritakan`, `rangkum`, etc.) from triggering false visitor self-introduction prompts. |
| `core/local_api_server.py` | `record_memory_pipeline_trace`, `list_memory_pipeline_traces`, `verify_persisted_memory_ids`, `GET /v1/diagnostics/memory_traces`, `_handle_chat_stream` | (1) Fixed `ExtractionBatchResult` parsing to read real attributes (`saved_items`, `updated_items`, `people_saved`, `episodes_saved`, `threads_updated`, `sensitive_saved`, `duplicate_count`, `rejected_policy_count`, `failed_count`, `persisted_categories`) plus `result.people_learned`. (2) Added explicit `memory_operation_status` enum (`PERSISTED`, `UPDATED`, `DUPLICATE`, `REJECTED_BY_POLICY`, `NO_CANDIDATE`, `FAILED`) and immediate post-commit SQLite read-back verification (`verified_in_db`). (3) Passed `previous_assistant_message` into `process_turn()`. (4) Emitted SSE `memory_write` event + enriched `done` payload. (5) Added privacy-safe ring buffer + JSONL trace log (`<db_dir>/logs/memory_pipeline_traces.jsonl`) and owner-only diagnostic endpoint `GET /v1/diagnostics/memory_traces` (403 for visitors/guests; zero raw personal fact values logged). |

### C. Tauri 2 Frontend Synchronization

| File | Fix Applied |
|---|---|
| `apps/desktop-tauri/src/types.ts` & `src/api.ts` | Added `MemoryOperationStatus`, `MemoryRetrievalTrace`, `MemoryWriteTrace`, `MemoryPipelineTraceItem`, `"memory_write"` SSE event type, and `coreApi.getMemoryTraces()`. |
| `apps/desktop-tauri/src/App.tsx`, `MemoryView.tsx`, `PeopleView.tsx` | Wired `memoryRevision` counter from `App.tsx` so verified `PERSISTED`/`UPDATED` chat writes automatically trigger `MemoryView` and `PeopleView` refreshes. |
| `apps/desktop-tauri/src/components/ChatView.tsx` | Distinguished DB-verified writes (`Tersimpan ke DB` / `Memori diperbarui`) from `REJECTED_BY_POLICY` / `FAILED` / unpersisted replies, and added an owner-only **Trace Memori (Owner)** section in the Inspector drawer showing privacy-safe read/write statuses and fact keys. |

---

## 2. Automated Deterministic Regression Verification (Groups A–E + Legacy Suites)

> **Scope note:** The results below are deterministic automated tests using **real temporary SQLite databases**, real `CassandraCoreRuntime`, real `MemoryManager` / `MemoryExtractor` / `MemoryRetriever` / `PersonRegistry` / `SpeakerSessionService`, and real loopback HTTP/SSE requests (capturing exact prompts sent to the LLM backend without calling GPU weights). Live Gemma 4 E4B Full-VRAM inference is verified separately in `docs/benchmarks/P0_PERSONAL_MEMORY_LIVE_GEMMA_ACCEPTANCE.md`.

### P0 Mandatory Regression Suite (`tests/test_p0_personal_memory_retrieval_and_write.py`)

| Test Group | Coverage | Result |
|---|---|---|
| **Group A — Existing Owner Facts** | Direct + LLM-routed owner full name (`profile.full_name`), university (`education.institution`), major (`education.major`) verified inside exact assembled system prompt; lookup command does not overwrite `education.major`. | **PASS** |
| **Group B — Person Facts & Strict Isolation** | Cici full name (`Cinta Dina Puspita` with `[PERSON_FACT]`, zero `CATATAN FAKTA TIDAK TERSEDIA`), UNNES, Kesehatan Masyarakat, `"Apa yang pernah aku ceritakan tentang Cici?"` (`THIRD_PARTY_PERSON`), zero owner leakage (`UDINUS`, `Teknik Informatika`, `Bengkel Koding`). | **PASS** |
| **Group C — Automatic Persistence, Q&A & Cold Restart** | Explicit owner full name, unregistered person full name (`Cici` -> `Cinta Dina Puspita`), person university + implicit major, owner university + major, capitalized possessive hobby (`Hobiku main gitar akustik.`), Q&A follow-up (`Semarang`), immediate `GET /v1/memory/items` & `GET /v1/people`, next-turn retrieval, privacy-safe `GET /v1/diagnostics/memory_traces` (zero raw values), and full **cold restart** persistence. | **PASS** |
| **Group D — Corrections** | `"Bukan, nama lengkapku adalah ..."` updates active `profile.full_name` in place, leaves exactly 1 active row, records old/new values in `memory_history`, and retrieves only the corrected value. | **PASS** |
| **Group E — Privacy & Isolation** | Owner sees authorized Cici facts; Cici (`SELF_CLAIMED`) blocked from owner People/diagnostics (`403`) & private Aris facts and never silently promoted to `OWNER_CONFIRMED`; Guest blocked from reading and writing owner memory; general web/knowledge turns never overwrite stored facts. | **PASS** |

### Full Legacy Regression Run (21 Test Suites)

- Command: `pytest` across 21 suites (`test_p0_personal_memory_retrieval_and_write.py`, `test_tauri_identity_and_memory_restoration.py`, `test_local_api_server.py`, `test_gemma_primary_runtime.py`, `test_retrieval_precision_grounding.py`, `test_person_centric_isolation.py`, `test_identity_relationship_grounding.py`, `test_adaptive_response_length.py`, `test_person_fact_attribution.py`, `test_person_entity_resolution.py`, `test_person_facts.py`, `test_person_names.py`, `test_person_attributes.py`, `test_personal_fact_resolver.py`, `test_personal_memory.py`, `test_multifact_batch_memory.py`, `test_m67_general_and_personal_knowledge.py`, `test_speaker_identity.py`, `test_speaker_sessions.py`, `test_attribution.py`, `test_prompt_manager.py`).
- Result: **828 passed, 0 failed** (plus final re-verification of 72/72 after sentence-level lookup command hardening).

---

## 3. Manual Owner Acceptance Status (Section 9)

**STATUS: PENDING OWNER VERIFICATION IN INSTALLED `CASSANDRA.exe`**  
*(Never marked complete until Aris personally executes steps 1–10 in the installed desktop app.)*

1. `[ ]` Open installed `CASSANDRA.exe`.
2. `[ ]` Verify Gemma 4 E4B Full-VRAM Text loads cleanly.
3. `[ ]` Ask `"Siapa nama lengkapku?"`.
4. `[ ]` Ask `"Siapa nama lengkap Cici?"`.
5. `[ ]` Ask `"Cici kuliah di mana?"` and `"Apa jurusan Cici?"`.
6. `[ ]` Provide one new harmless personal fact (e.g. hobby).
7. `[ ]` Open the Memory view and verify the fact appears immediately.
8. `[ ]` Close `CASSANDRA.exe` completely and reopen it.
9. `[ ]` Ask about the newly supplied fact again and verify recall.
10. `[ ]` Confirm no leftover `llama-server.exe` process remains after closing the app.
