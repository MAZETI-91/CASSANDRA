# CASSANDRA P0 — Personal Memory Retrieval & Automatic Persistence Root-Cause Audit

**Project:** CASSANDRA  
**Branch:** `feature/qwen35-runtime`  
**Audit Date:** 2026-12-15  
**Scope:** End-to-end forensic audit of P0-A (personal memory read/retrieval regression) and P0-B (automatic memory extraction/write & UI sync regression) on the Tauri 2 + Python Core + Gemma 4 E4B Q4_K_M Full-VRAM runtime.  
**Production Database Safety:** Read-only metadata inspection only. Zero edits were made to `data/cassandra.db` during this audit; all live-trace reproductions were executed against isolated temporary SQLite databases.

---

## Executive Summary

**Conclusion: This is NOT a Gemma 4 E4B model-quality failure.** Every reported P0-A and P0-B failure has deterministic, reproducible software root causes inside CASSANDRA's retrieval intent analysis, context assembly, extraction attribution, and Tauri local API wiring:

1. **P0-A (Read Path — 4 Proven Root Causes):**
   - **R1 (5-Layer `nama lengkapku` Suffix Bug):** Trailing `\b` boundaries and missing `-ku/-nya` suffix support across `core/conversation_depth.py`, `continual_learning/memory/context_assembler.py`, `continual_learning/memory/memory_retriever.py`, `rag/knowledge_router.py`, and `continual_learning/memory/personal_fact_resolver.py` caused queries containing `"nama lengkapku"` (when not matching the narrow deterministic regex) to set `memory_relevance_allowed=False`, classify `subject_scope=UNKNOWN`, and trigger `full_name_suppressed` in `memory_retriever.py:1695`. Production `data/cassandra.db` confirms `profile.full_name` (`memory_id=0a62a46b-aeaa-4524-a6d2-e27a3acdb950`) has `last_accessed_at = None` (never accessed once since creation on 2026-12-12).
   - **R2 (Anti-Truth Prompt Injection on Person Full Name — `"Siapa nama lengkap Cici?"`):** `memory_retriever.py:1811–1835` checks `kept_person_facts_count == 0` for `SPECIFIC_ATTRIBUTE` + `THIRD_PARTY_PERSON` when `requested_fact_keys = ("profile.full_name",)`. Because a person's canonical full name lives on `PersonRecord.canonical_name` (NOT inside `person.facts`), `kept_person_facts_count` is `0`. `memory_retriever.py` therefore sets `missing_requested_fact = True` and injects **`- CATATAN FAKTA TIDAK TERSEDIA: Informasi untuk (profile.full_name) pada PERSON: ... belum tersimpan di memori lokal. Sampaikan secara jujur bahwa kamu belum mengetahuinya tanpa mengarang.`** right beneath `- Canonical name: ...`, PLUS `ATURAN GROUNDING FAKTA KOSONG`. Gemma literally obeys the contradictory system prompt and says it does not know!
   - **R3 (Subject-Scope Pollution on `"Apa yang pernah aku ceritakan tentang Cici?"`):** `context_assembler.py:914–940` classifies `"Apa yang pernah aku ceritakan tentang Cici?"` as `SubjectScope.BOTH` (because both `"aku"` and `"Cici"` appear), leaking unrelated Device Owner episodes/facts (e.g., internship topics) into a Cici-focused recall query instead of isolating Cici's facts and Cici-linked episodes.
   - **R4 (Weak Source-Class & Provenance Formatting + `strategy.memory_relevance_allowed` Veto):** `core/inference.py:2641–2646` lets `strategy.memory_relevance_allowed=False` veto `PERSONAL_ONLY` retrieval, and assembled prompts lacked uniform 6-class source labels (`PERSONAL_MEMORY`, `PERSON_FACT`, `SOCIAL_MEMORY`, `LOCAL_KNOWLEDGE`, `EXTERNAL_WEB`, `MODEL_KNOWLEDGE`) with explicit subject/source/attribution/verification metadata on every injected fact.

2. **P0-B (Write Path & Tauri API/UI — 6 Proven Root Causes):**
   - **W1 (Broken `ExtractionBatchResult` Attribute Inspection in `core/local_api_server.py:2547–2565`):** `local_api_server.py` reads `batch.outcomes`, `batch.saved_episodes`, `batch.saved_people`, `batch.saved_rules` — **none of which exist on `ExtractionBatchResult`** (real fields are `saved_items`, `updated_items`, `people_saved`, `episodes_saved`, `threads_updated`, `sensitive_saved`, `total_persisted`, `persisted_categories`). Result: `memory_saved_count` was **always `0`**, `session_saved_memories_count` stayed `0`, and Tauri UI never received persisted counts or refresh signals.
   - **W2 (Zero Context from Preceding Assistant Question — Q&A Follow-Up Blindness):** When CASSANDRA asks for missing personal info (e.g., `"Siapa nama lengkapmu?"`, `"Siapa nama lengkap Cici?"`, `"Cici kuliah di mana?"`) and the owner replies concisely with the answer, `MemoryExtractor.process_turn()` receives only `user_message` and `recent_user_messages` — never `previous_assistant_message`. Extraction deterministically returns `status='no_candidates'`, matching the exact production telemetry (15/15 recent `memory_extraction_events` in `data/cassandra.db` ended in `no_candidates, candidates_found=0, saved_count=0`).
   - **W3 (Capitalized First-Person Possessive Misclassified as Third-Party Person in `core/attribution.py:194–230`):** `find_clause_subject("Hobiku main gitar akustik")` matches `_NAMED_SUBJECT_RE` (because `"Hobiku"` is capitalized and followed by predicate `"main"`!) and returns `ClauseSubject(is_speaker=False, name='Hobiku')`. `memory_extractor.py:1115` then drops the valid `profile.hobbies` candidate because `about_other=True`! Same hazard affects any sentence starting with `"Hobiku"`, `"Jurusanku"`, `"Kampusku"`, `"Pekerjaanku"`, `"Targetku"`, `"Domisiliku"`, etc.
   - **W4 (Missing Natural Indonesian Extraction Patterns for Owner & Person Facts):**
     - `core/person_facts.py:106, 288`: `"Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat."` drops `education.major` because `study_major` requires repeating the noun `jurusan`/`prodi`/`program studi` after `mengambil`.
     - `continual_learning/memory/memory_extractor.py:353`: `"Aku kuliah di UDINUS jurusan Teknik Informatika."` drops `education.major` because `_EDUCATION_MAJOR_ONLY_PATTERNS` expects `(aku|saya) (kuliah|mahasiswa) jurusan ...` with no `"di <institution>"` between `kuliah` and `jurusan`.
     - `core/person_names.py:816, 1173` + `person_extractor.py:294`: `"Nama lengkap Cici adalah Cinta Dina Puspita."` returns 0 candidates when `"Cici"` is not yet in `memory_people` (e.g., fresh registration or alias-first full-name statement) because `full_name_of` only matches already-known names.
   - **W5 (Post-Turn Extraction Bypassed when `used_model=False` + No Structured Operation Status / Post-Commit Verification):** `core/local_api_server.py:2530` skipped `process_turn()` when `result.used_model` was `False`, did not compute or emit explicit operation states (`EXTRACTED`, `PERSISTED`, `UPDATED`, `DUPLICATE`, `REJECTED_BY_POLICY`, `NO_CANDIDATE`, `FAILED`), and lacked post-commit retrieval verification and privacy-safe diagnostic tracing.
   - **W6 (Tauri Frontend Lacked Automatic Memory/People Refresh on Chat Writes):** `apps/desktop-tauri/src/App.tsx`, `ChatView.tsx`, `MemoryView.tsx`, and `PeopleView.tsx` had no shared `memoryRevision` signal triggered by verified SSE persistence events and no distinction in Chat UI between verified DB commits vs unpersisted assistant acknowledgments.

---

## Audit A — Read Path Forensic Trace (10 Mandatory Questions)

### Production Database Inventory (`data/cassandra.db`, Read-Only Metadata)

| Table | Active / Total Records | Relevant Schema & Key Findings |
|---|---:|---|
| `user_profiles` | 3 profiles | `user_aris` (`role=owner`, `preferred_name=Aris`, `full_name=NULL`, `memory_enabled=1`), `user_guest` (`guest`), `user_cici` (`secondary`, linked to known person UUID, `link_evidence=self`) |
| `memory_items` (`user_aris`) | 9 active | `profile.full_name` (`created_at=2026-12-12`, **`last_accessed_at=None`**), `profile.preferred_name`, `profile.name`, `education.major`, `education.institution`, `education.current_semester`, `experience.internship.program`, `experience.internship.role`, `experience.internship.responsibilities` |
| `memory_people` (`user_aris`) | 1 active | 1 confirmed partner record with multi-word `canonical_name`, `preferred_reference`, 1 alias, 2 structured facts (`education.institution`, `education.major`, `src=OWNER_STATEMENT`, `conf=0.90`, `status=active`) |
| `memory_episodes` (`user_aris`) | 4 active | Longitudinal episodes exist (including internship/health episodes) |
| `memory_extraction_events` | Recent 15 turns | **15/15 recent turns:** `status='no_candidates'`, `candidates_found=0`, `saved_count=0`, `updated_count=0` |
| `inference_logs` (2026-12-15 live Tauri sessions) | 12 recent turns | **10/12 recent turns** show `input_tokens` 796–928 (base system prompt with little/zero personal memory injected); `memory_access_logs` confirms `profile.full_name` was **never accessed once** |

### Answers to All 10 Audit A Questions

| # | Audit Question | Forensic Finding (Exact File, Function & Line) |
|---|---|---|
| **1** | **Do the expected facts actually exist in `data/cassandra.db`?** | **YES.** `user_aris` has active `profile.full_name`, `education.institution`, `education.major`, `education.current_semester`, `experience.internship.*` in `memory_items`, and 1 active `memory_people` record for Cici with full `canonical_name`, alias, relationship `partner`, and active structured facts `education.institution` and `education.major`. |
| **2** | **Which `profile_id` / `owner_id` / `person_id` do they belong to?** | Owner facts live in `memory_items` under `profile_id='user_aris'`. Cici's record lives in `memory_people` under `profile_id='user_aris'` with stable UUID `person_id` (`3a0b7212-...`). |
| **3** | **What `ActiveSpeakerContext` and `ProfileContext` are active during the Tauri chat request?** | `core/local_api_server.py:2501–2503` binds `runtime.memory_manager.profile_context.bound(pre.session.profile_id, pre.session.speaker)` with `profile_id='user_aris'`, `role=OWNER`, `state=OWNER_CONFIRMED`. Profile binding itself is healthy. |
| **4** | **Is personal memory retrieval actually executed on the turn?** | **OFTEN NO for owner full-name & conversational recall phrasings!** In `core/inference.py:2641–2646`, for `PERSONAL_ONLY` turns `should_retrieve_personal` delegates to `strategy.memory_relevance_allowed`. In `core/conversation_depth.py:321`, `_DIRECT_FACT_PERSONAL_RE` misses `"nama lengkapku"` (and casual phrasing variations), causing fallthrough to `_SIMPLE_FACTUAL_OR_OPINION_Q_RE` (`line 1307`), which sets **`memory_relevance_allowed = False`**, skipping `memory_retriever.retrieve()` completely! |
| **5** | **Which retrieval module ran (PersonalMemory, SocialMemory, PersonRegistry, HybridRAG, Exa)?** | For direct exact match `"Siapa nama lengkapku?"`, `core/inference.py:1587` runs `PersonalFactResolver.resolve()`. For slight variants (`"Nama lengkapku apa?"`, `"Kamu tahu nggak nama lengkapku?"`, `"Tolong sebutkan nama lengkapku ya"`), it misses `PersonalFactResolver` and enters `_run_llama_cpp_locked` (`core/inference.py:2653`). For person queries (`"Siapa nama lengkap Cici?"`, `"Cici kuliah di mana?"`), `MemoryRetriever.retrieve()` runs `LongitudinalMemoryStore` (`PersonRegistry`) + `SQLiteFTS5RetrievalBackend`. `AgenticRagOrchestrator` runs at `core/inference.py:2946` and routes personal queries to `PERSONAL_ONLY` (Exa is not invoked for personal queries). |
| **6** | **What raw candidates were returned?** | On an isolated copy of `data/cassandra.db`: (a) `"Siapa nama lengkapku?"` via `MemoryRetriever.retrieve()` returned all 9 active owner `memory_items` as Stage 1 candidates (`stage1_ranked_all`), including `profile.full_name`; (b) `"Siapa nama lengkap Cici?"` resolved Cici's `PersonRecord` (`canonical_name`, `preferred_reference`, 2 facts); (c) `"Cici kuliah di mana?"` resolved Cici + `education.institution`; (d) `"Apa yang pernah aku ceritakan tentang Cici?"` resolved Cici + ALL owner episodes via FTS/list. |
| **7** | **Were candidates filtered out, dropped, misranked, or suppressed?** | **YES — THREE CRITICAL FILTERING FAILURES:** (1) `context_assembler.py:712` (`r"\b(?:nama\s+lengkap|...)\b"`) and `memory_retriever.py:177` (`_FULL_NAME_QUERY_RE`) have trailing `\b`, so `"nama lengkapku"` fails both regexes -> `asking_full_name = False` -> `memory_retriever.py:1695` rejects `profile.full_name` with **`reason="full_name_suppressed"`**! (2) For `"Siapa nama lengkap Cici?"`, `filter_person_facts_for_intent` filters `person.facts` to `requested_fact_keys=("profile.full_name",)` -> `kept_facts=[]` (`kept_person_facts_count=0`), causing `memory_retriever.py:1826` to trigger `missing_requested_fact = True` even though `person.canonical_name` IS present! (3) For `"Apa yang pernah aku ceritakan tentang Cici?"`, `context_assembler.py:914–940` sets `SubjectScope.BOTH`, allowing unrelated Device Owner episodes/facts into the assembled context. |
| **8** | **What exact assembled context was produced before prompt construction?** | Verified empirically via isolated prompt capture: for `"Siapa nama lengkap Cici?"`, `memory_retriever.py:1011–1036` emitted `- Canonical name: <full name>`, immediately followed at `line 1832` by **`- CATATAN FAKTA TIDAK TERSEDIA: Informasi untuk (profile.full_name) pada PERSON: ... belum tersimpan di memori lokal. Sampaikan secara jujur bahwa kamu belum mengetahuinya tanpa mengarang.`**! For `"Tolong sebutkan nama lengkapku ya"` / `"Nama lengkapku apa?"`, `context_block` completely omitted `profile.full_name`. |
| **9** | **Did the final prompt sent to Gemma actually contain the retrieved facts?** | **NO / CONTRADICTORY:** (a) Owner full-name LLM path: `profile.full_name` was **absent** from Gemma's system prompt. (b) Person full-name (`"Siapa nama lengkap Cici?"`): Gemma's system prompt contained BOTH `- Canonical name` AND a higher-priority explicit directive `CATATAN FAKTA TIDAK TERSEDIA ... Sampaikan secara jujur bahwa kamu belum mengetahuinya` + `ATURAN GROUNDING FAKTA KOSONG (profile.full_name)` from `build_response_grounding_instruction()` (`core/inference.py:2816`). |
| **10** | **Was the context truncated, overridden by another prompt block, or ignored by Gemma?** | `PromptManager.build_prompt()` (`core/prompt_manager.py:288–291`) did NOT drop the facts due to token truncation (total memory block was ~180–260 tokens vs 240–760 cap). Instead, **context assembly actively suppressed `profile.full_name` (owner) and actively injected a false "fact unavailable" directive (person)** before `PromptManager` even built the message! Gemma faithfully obeyed the broken system prompt. |

---

## Audit B — Write Path Forensic Trace

Traced the complete chain: `User Message → Speaker Attribution → MemoryExtractor → MemoryPolicy → MemoryManager / PersonRegistry → SQLite Commit → local_api_server.py → Tauri UI`.

| Failure Point | Exact Location | Reproducible Failure Mechanism |
|---|---|---|
| **W1: Non-existent batch attributes** | `core/local_api_server.py:2545–2567` | Inspects `batch.outcomes`, `batch.saved_episodes`, `batch.saved_people`, `batch.saved_rules`. Actual `ExtractionBatchResult` (`memory_extractor.py:56–116`) exposes `saved_items`, `updated_items`, `people_saved`, `episodes_saved`, `threads_updated`, `sensitive_saved`, `total_persisted`, `persisted_categories`. `memory_saved_count` is ALWAYS `0`. |
| **W2: Missing assistant question context** | `core/local_api_server.py:2531–2536` & `memory_extractor.py:2623–2638` | `process_turn()` ignores the immediately preceding assistant question (`isolated_history[-1]`). When CASSANDRA asks `"Siapa nama lengkapmu?"` / `"Cici kuliah di mana?"` and the user replies `"Muhamad Aris Setiawan"` / `"UNNES"`, extraction returns `no_candidates`. |
| **W3: Possessive subject false-positive** | `core/attribution.py:145–230` (`find_named_subject`, `find_clause_subject`) | `"Hobiku main gitar akustik."` starts with capitalized `"Hobiku"` + predicate `"main"` -> matched by `_NAMED_SUBJECT_RE` as `ClauseSubject(is_speaker=False, name='Hobiku')` -> `memory_extractor.py:1115` (`about_other=True`) discards the valid `profile.hobbies` candidate! |
| **W4a: Person major without repeated noun** | `core/person_facts.py:106, 284–291` | `"Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat."` omits the word `"jurusan"`/`"prodi"` before `"Kesehatan Masyarakat"`. `study_major` fails to match -> `education.major` is silently dropped. |
| **W4b: Owner `kuliah di <X> jurusan <Y>`** | `continual_learning/memory/memory_extractor.py:337–356` | `"Aku kuliah di UDINUS jurusan Teknik Informatika."` matches `_EDUCATION_INSTITUTION_ONLY_PATTERNS` (`UDINUS`) but misses `_EDUCATION_MAJOR_ONLY_PATTERNS` (which expects `(aku|saya) kuliah jurusan ...` without `di UDINUS` in between) -> `education.major` is dropped. |
| **W4c: Person full name for unregistered alias** | `core/person_names.py:816, 1164–1191` & `person_extractor.py:294–330` | `"Nama lengkap Cici adalah Cinta Dina Puspita."` fails when `"Cici"` is not yet in `memory_people` because `full_name_of` only matches `known` people, not an explicit capitalized alias before `adalah|itu|yaitu|:`. |
| **W5: Post-turn skip + missing status/verification** | `core/local_api_server.py:2527–2544` | Skips `process_turn()` when `result.used_model=False`; emits no structured `memory_operation_status` enum (`EXTRACTED` / `PERSISTED` / `UPDATED` / `DUPLICATE` / `REJECTED_BY_POLICY` / `NO_CANDIDATE` / `FAILED`); performs no post-commit SQLite retrieval check. |

---

## Audit C — Context Assembly & 6-Class Source Attribution Findings

1. `core/prompt_manager.py:110–127` uses only two coarse banners (`[SUMBER: PERSONAL_MEMORY]` and `[SUMBER: LOCAL_KNOWLEDGE / EXTERNAL_WEB]`) and does not explicitly separate `PERSONAL_MEMORY`, `PERSON_FACT`, and `SOCIAL_MEMORY` inside the assembled personal/social context block.
2. `memory_retriever.py:205–214` (`format_memory_fact_line`) and `memory_retriever.py:1011–1036` do not consistently expose structured subject, speaker/source, attribution, verification state (`OWNER_CONFIRMED`, `SELF_CLAIMED`, etc.), and provenance on every injected line (for example, `PersonRecord.canonical_name` is emitted only as a raw header line, not as an attributed `PERSON_FACT` entry with verification status).
3. `core/inference.py:2641–2646` allows `strategy.memory_relevance_allowed=False` to block retrieval even when `m67_decision.mode == PERSONAL_ONLY`.

---

## Audit D — Tauri API & Frontend Wiring Findings

1. `core/local_api_server.py:2545–2668`:
   - `GET /v1/memory`, `GET /v1/people`, `POST /v1/chat/stream` all execute on the same `CassandraCoreRuntime` instance and the same resolved `data/cassandra.db` path (no split-DB bug!).
   - However, `/v1/chat/stream` always sent `"memory_saved_count": 0` and `"memories_saved_total": 0` due to Bug **W1**, and did not send `memory_operation_status`, `memory_write_trace`, or `memory_retrieval_trace` in SSE events.
   - No privacy-safe owner-only diagnostic trace endpoint existed to inspect per-turn retrieval & write outcomes.
2. `apps/desktop-tauri/src/App.tsx`, `ChatView.tsx`, `MemoryView.tsx`, `PeopleView.tsx`:
   - `MemoryView` (`line 102–104`) and `PeopleView` only reload when switching category/speaker or clicking Refresh manually — no `memoryRevision` prop propagates verified SSE write events from `ChatView` to trigger automatic refresh.
   - `ChatView` did not display verified persistence status badges (`PERSISTED` / `UPDATED` / `REJECTED_BY_POLICY` / `FAILED`) on assistant turns, so users could not distinguish model acknowledgement text from confirmed SQLite persistence.

---

## Remediation Plan Summary

All identified defects map directly to surgical, non-destructive fixes preserving `data/cassandra.db` schema, Gemma 4 E4B Full-VRAM D3, `SpeakerSessionService`, and existing M5.6/M5.7/M6.7 tests:
1. Fix all 5 `nama lengkapku` / personal-intent regex & routing defects (`conversation_depth.py`, `context_assembler.py`, `memory_retriever.py`, `knowledge_router.py`, `personal_fact_resolver.py`, `inference.py`).
2. Fix `THIRD_PARTY_PERSON` + `profile.full_name` satisfaction from `PersonRecord.canonical_name` and fix `ceritakan tentang <person>` subject isolation in `context_assembler.py` & `memory_retriever.py`.
3. Add explicit 6-class source attribution & structured provenance headers in `memory_retriever.py` / `prompt_manager.py`.
4. Fix `core/attribution.py` possessive-word guard, `core/person_facts.py` implicit major extraction, `core/person_names.py` + `person_extractor.py` unregistered full-name registration, `memory_extractor.py` owner `kuliah di X jurusan Y` + Q&A follow-up context extraction (`previous_assistant_message`) + clean correction supersede.
5. Fix `core/local_api_server.py` `ExtractionBatchResult` parsing, add structured `memory_operation_status` + post-commit SQLite verification + privacy-safe diagnostic trace log/endpoint (`GET /v1/diagnostics/memory_traces`), and wire Tauri frontend auto-refresh + verified persistence status UI.
