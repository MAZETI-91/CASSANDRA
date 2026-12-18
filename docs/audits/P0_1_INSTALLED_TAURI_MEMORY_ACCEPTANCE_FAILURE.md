# CASSANDRA P0.1 — Installed Tauri App Memory Acceptance Failure Audit & Fix

**Status:** Fixes Implemented, Rebuilt & Live-Verified Against Production DB Clone — **P0 / P0.1 REMAINS OPEN PENDING MANUAL OWNER ACCEPTANCE IN INSTALLED `CASSANDRA.exe`**  
**Priority:** P0 — Blocking  
**Branch:** `feature/qwen35-runtime` (base commit `ffe45d6` + uncommitted P0 & P0.1 working changes)  
**Target Binary:** `C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe`  
**Primary Runtime Model:** `gemma4-e4b-q4-k-m-text-fullvram` (Gemma 4 E4B Q4_K_M Full-VRAM D3)  
**Audit Date (UTC):** `2026-12-15`

---

## 1. Installed Build & Runtime Identity Verification

Before modifying any code, the installed standalone Tauri 2 application, launcher metadata, running processes, and production SQLite database were verified directly.

| Item | Pre-Fix Audit Observation | Post-Fix Rebuilt Artifact |
|---|---|---|
| Installed executable | `C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe` | Same path (reinstalled) |
| Executable size | `9,660,928` bytes | `9,660,928` bytes |
| Executable SHA-256 | `3bbc73b785082cd1d0bf6742b291f915af919ef171d8619a70915cace2963759` | `524b8a200142e7064ad37a7a9e23e6d8e3217ec2f0994fc11b2328b5d38ad7dc` |
| Binary parity (`installed == dist == release`) | **True** (byte-identical) | **True** (byte-identical) |
| Launcher config (`cassandra_launcher.json`) | `project_root = D:\Experiment Area\Project\CASSANDRA`<br>`python_exe = D:\Experiment Area\Project\CASSANDRA\.venv\Scripts\python.exe` | Identical |
| Last recorded standalone launch (`data/runtime_pids.json`) | `session_id = sess-d94341711b`, `launch_origin = standalone_windows`, `parent_chain = python.exe > CASSANDRA.exe > explorer.exe`, closed cleanly at `2026-12-15T08:43:34Z` | 0 orphan `CASSANDRA.exe` / `llama-server.exe` processes |
| Active model during failing session | `gemma4-e4b-q4-k-m-text-fullvram` (`residency_mode = full_vram`, 5 inferences at `31.6–31.8 tok/s`) | `gemma4-e4b-q4-k-m-text-fullvram` (`residency_mode = full_vram`, `~39.2–40.7 tok/s`) |
| Resolved canonical SQLite DB path | `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db` | Identical |
| Production DB size & SHA-256 | `999,424` bytes · `1817781094a719911aaf925a21fada7ca8dc9cf64e869be69fd7336ab88cd2ad` | Identical (`untouched`, `PRAGMA integrity_check = ok`) |
| Explicit pre-P0.1 DB backup | — | `D:\Experiment Area\Project\CASSANDRA\data\backups\cassandra_pre_p01_20261215_090046Z.db` (matching SHA-256, `integrity_check = ok`) |

**Key ruling-out finding:** The installed app was **NOT** running a stale build, an old Python interpreter, a stray API process, or a temporary test DB. It was executing the exact P0 backend against the canonical production `data/cassandra.db`.

---

## 2. Production Database Read-Only Inventory

Read-only SQLite inspection of `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db` confirmed that all expected canonical facts already exist and are active:

### 2.1 Device Owner (`user_aris`)
- **Profile row (`user_profiles`):** `profile_id = user_aris`, `profile_type = owner`, `display_name = Aris`, `preferred_name = Aris`, `memory_enabled = 1`.
- **Active `memory_items` count:** `9` active records under `user_aris`:
  - `profile.full_name` (`memory_id = 0a62a46b-aeaa-4524-a6d2-e27a3acdb950`, `status = active`, `extraction_method = rule_structured`, created `2026-12-12T14:04:10Z`, **`last_accessed_at = None`**) — verified exact match for `Muhamad Aris Setiawan`.
  - Plus active `profile.preferred_name`, `profile.name`, `education.major`, `education.institution`, `education.current_semester`, `experience.internship.program`, `experience.internship.role`, `experience.internship.responsibilities`.

### 2.2 PersonRegistry Record — Cici (`memory_people` & `relationship_records`)
- **`person_id`:** `3a0b7212-4d3e-46b5-b8bb-5140f2eb31b5` (`profile_id = user_aris`, `status = active`).
- **Canonical name:** `Cinta Dina Puspita` · **Preferred reference:** `Cici` · **Aliases:** `["Cinta"]`.
- **Relationship:** `partner` (`relationship_status = active`, `relationship_records.verification_status = OWNER_CONFIRMED`, `source = owner`).
- **Active structured person facts (`relevant_context_json`):**
  1. `education.institution = UNNES` (`source = OWNER_STATEMENT`, `confidence = 0.9`, `status = active`).
  2. `education.major = Kesehatan Masyarakat` (`source = OWNER_STATEMENT`, `confidence = 0.9`, `status = active`).

---

## 3. Forensic Trace of the Real Installed-App Session

All 5 turns from Aris's real standalone session (`sess-018682ff5f`, `2026-12-15T08:34:31Z`–`08:37:08Z`) were captured in `data/logs/memory_pipeline_traces.jsonl` and correlated with `conversation_sessions` & `inference_logs`:

| Turn | Timestamp (UTC) | `request_id` | Active Profile / Speaker / State | Retrieval Executed | Exclusion Reason | Write Status | `candidates_found` |
|---:|---|---|---|---|---|---|---:|
| 1 | `08:34:31` | `859e44b2-3531-4ee2-82d9-7bc03bc43381` | `user_guest` / `person` / `conflicting` | `false` | `retrieval_skipped:PERSONAL_ONLY` | **`REJECTED_BY_POLICY`** | `0` |
| 2 | `08:34:52` | `d6c3e5f8-cd94-4418-a513-3900188907a8` | `user_guest` / `person` / `conflicting` | `false` | `retrieval_skipped:PERSONAL_ONLY` | **`REJECTED_BY_POLICY`** | `0` |
| 3 | `08:35:17` | `0f222b2c-8b33-4b06-9ae8-4e4a88f07ee7` | `user_guest` / `person` / `conflicting` | `false` | `retrieval_skipped:PERSONAL_ONLY` | **`REJECTED_BY_POLICY`** | `0` |
| 4 | `08:35:42` | `49bb176d-c372-4bda-9907-b636a839cd1d` | `user_aris` / `owner` / `identified` (after clicking *Ini Aris*) | `false` | `retrieval_skipped:PERSONAL_ONLY` | `NO_CANDIDATE` | `0` |
| 5 | `08:37:08` | `d61298f9-4349-4b15-a209-ae99ed276ffa` | `user_aris` / `owner` / `identified` (**`sebutin nama panjangku`**) | **`false`** | **`retrieval_skipped:PERSONAL_ONLY`** | `NO_CANDIDATE` | `0` |

---

## 4. Proven Root Causes

### Root Cause 1 — `sebutin nama panjangku` Skipped Retrieval Entirely & Suppressed `profile.full_name`
Dry-run tracing of `sebutin nama panjangku` against the pre-fix code proved a **five-layer blind spot** for the Indonesian colloquial synonym `nama panjang` (and imperative lookups without `?`):

1. **`continual_learning/memory/personal_fact_resolver.py` (`_FULL_NAME_LOOKUP_PATTERNS`):** Only matched `nama lengkap`, never `nama panjang` -> returned `matched = False`.
2. **`core/conversation_depth.py` (`_DIRECT_FACT_PERSONAL_RE` & `_LONGITUDINAL_REF_RE`):** Missed `nama panjang` / `panjangku` -> classified the 3-word imperative without `?` as `reason = short_casual_message` with **`memory_relevance_allowed = False`**.
3. **`rag/knowledge_router.py` (`_PERSONAL_SELF_RE`):** Missed `panjangku` / `nama panjang` -> classified `sebutin nama panjangku` as `intent_type = casual_or_general_chat`, **`needs_personal_memory = False`**.
4. **`core/inference.py` (`should_retrieve_personal`):** Required `strategy.memory_relevance_allowed or "?" in cleaned_message` -> evaluated to **`False`**, skipping `MemoryRetriever.retrieve()` completely (`exclusion_reasons = ["retrieval_skipped:PERSONAL_ONLY"]`, `source_classes = ["MODEL_KNOWLEDGE"]`). Because Gemma never received `profile.full_name`, it honestly replied *"Maaf ya Aris, aku tidak tahu nama panjang kamu."*
5. **Even if retrieval had run (`Apa nama panjangku?` with `?`), `continual_learning/memory/context_assembler.py` (`_FIRST_PERSON_EXPLICIT_RE`, `_SPECIFIC_ATTRIBUTE_RULES`) and `continual_learning/memory/memory_retriever.py` (`_FULL_NAME_QUERY_RE`, `_CATEGORY_HINTS`, `_KEY_INTENT_BOOSTS`) ALSO lacked `nama panjang`**, causing Stage 2 Context Assembly to suppress `profile.full_name` (`full_name_suppressed`) and inject only `profile.preferred_name = Aris`.
6. **Bonus catch found during regression testing:** `context_assembler.py` `_QUESTION_OR_LOOKUP_CUE_RE` lacked `jelas(?:in|kan)`, and `_SPECIFIC_ATTRIBUTE_RULES` lacked bare possessive forms `kampusku` / `jurusanku`, which caused multi-attribute imperative prompts like *"Tolong jelaskan nama panjangku secara singkat ya"* to leak unrelated facts or miss attributes.

### Root Cause 2 — Misleading Yellow `Tidak disimpan (kebijakan privasi)` Labels on Non-Fact Turns
In `core/local_api_server.py` (lines 2697–2700), whenever `can_store_turn` was `False` (e.g., Turns 1–3 while speaker state was `user_guest` / `conflicting`), the backend unconditionally stamped:
```python
memory_operation_status = "REJECTED_BY_POLICY"
memory_write_trace["stages"] = ["policy_blocked_speaker_or_privacy"]
```
**even when `candidates_found == 0`** (normal questions or casual chat with nothing to store). Similarly, when `can_store_turn` was `True`, low-confidence non-candidates (`rej_conf_n > 0`) were lumped into `REJECTED_BY_POLICY`. `ChatView.tsx` faithfully rendered each message's own `m.meta.memory_operation_status` (no cross-turn UI state leak was found), turning every blocked-turn question into a misleading yellow `Tidak disimpan (kebijakan privasi)` warning.

---

## 5. Files & Functions Modified

| File | Function / Symbol Changed | Summary of Fix |
|---|---|---|
| [`personal_fact_resolver.py`](file:///D:/Experiment Area/Project/CASSANDRA/continual_learning/memory/personal_fact_resolver.py) | `_FULL_NAME_LOOKUP_PATTERNS` | Added `nama panjang` & `nama resmi` alongside `nama lengkap` (`sebutin/sebutkan`, `siapa/apa`, `ingat/tahu`). |
| [`conversation_depth.py`](file:///D:/Experiment Area/Project/CASSANDRA/core/conversation_depth.py) | `_DIRECT_FACT_PERSONAL_RE`, `_LONGITUDINAL_REF_RE` | Recognized `nama panjang` / `panjangku` and imperative `sebutin/sebutkan nama ...` as `DIRECT_FACT` with `memory_relevance_allowed = True`. |
| [`context_assembler.py`](file:///D:/Experiment Area/Project/CASSANDRA/continual_learning/memory/context_assembler.py) | `_QUESTION_OR_LOOKUP_CUE_RE`, `_FIRST_PERSON_EXPLICIT_RE`, `_SPECIFIC_ATTRIBUTE_RULES` | Added `nama panjang` / `panjangku` to `profile.full_name` & first-person detection; added `jelas(in\|kan)` and possessive `kampusku`/`jurusanku` matchers for strict attribute precision. |
| [`memory_retriever.py`](file:///D:/Experiment Area/Project/CASSANDRA/continual_learning/memory/memory_retriever.py) | `_CATEGORY_HINTS`, `_KEY_INTENT_BOOSTS`, `_FULL_NAME_QUERY_RE` | Added `panjang`, `panjangku`, `nama panjang`, `nama resmi` so `profile.full_name` is boosted and never falsely suppressed. |
| [`knowledge_router.py`](file:///D:/Experiment Area/Project/CASSANDRA/rag/knowledge_router.py) | `_PERSONAL_SELF_RE` | Added `panjangku` and `nama (lengkap\|panjang\|resmi)(ku\| saya\| aku)` (without matching bare `panjang`, preserving general external queries). |
| [`memory_extractor.py`](file:///D:/Experiment Area/Project/CASSANDRA/continual_learning/memory/memory_extractor.py) | `_FIRST_PERSON_UTTERANCE_RE`, `_FULL_NAME_PATTERNS`, `_NAME_PATTERNS`, `_is_clean_person_name`, `_extract_qa_followup` | Added consistent `nama panjang` support for declarative extraction & Q&A follow-ups. |
| [`attribution.py`](file:///D:/Experiment Area/Project/CASSANDRA/core/attribution.py) | `_FIRST_PERSON_POSSESSIVE_ATTR_RE`, `_FIRST_PERSON_POSSESSIVE_CLAUSE_RE` | Added `panjang` (`panjangku`) for consistent first-person subject attribution. |
| [`inference.py`](file:///D:/Experiment Area/Project/CASSANDRA/core/inference.py) | `_IMPERATIVE_PERSONAL_LOOKUP_RE`, `should_retrieve_personal` | Defense-in-depth: imperative personal lookups without `?` (`sebutin`, `sebutkan`, `kasih tahu`, `jelaskan`, `ceritakan`, `rangkum`) never skip retrieval on `PERSONAL_ONLY` recall intents. |
| [`local_api_server.py`](file:///D:/Experiment Area/Project/CASSANDRA/core/local_api_server.py) | `handle_chat_stream` (`not can_store_turn` & batch status mapping) | Added strictly read-only candidate/save-intent check when `not can_store_turn` (ZERO DB writes!). Emits `REJECTED_BY_POLICY` **only** when actual candidates or explicit save requests were blocked; emits `NO_CANDIDATE` for ordinary greetings/questions with `candidates_found == 0`. Separated low-confidence skips from privacy rejections. |
| [`App.tsx`](file:///D:/Experiment Area/Project/CASSANDRA/apps/desktop-tauri/src/App.tsx) | `handleConfirmOwner` | Also calls `bumpMemoryRevision()` on explicit owner confirmation so Memory/People views always refresh immediately. |
| [`ChatView.tsx`](file:///D:/Experiment Area/Project/CASSANDRA/apps/desktop-tauri/src/components/ChatView.tsx) | Message status badge | Added clear hover tooltip on `Tidak disimpan (kebijakan privasi)` clarifying it only applies to blocked fact candidates. |
| [`test_p0_personal_memory_retrieval_and_write.py`](file:///D:/Experiment Area/Project/CASSANDRA/tests/test_p0_personal_memory_retrieval_and_write.py) | Groups G & H (`test_p01_*`) | Added regression coverage for all 7 P0.1 queries, LLM-path `nama panjangku`, `Hobiku bermain gitar akustik.`, and guest `NO_CANDIDATE` vs `REJECTED_BY_POLICY` isolation. |

---

## 6. Automated Regression Test Results

- `tests/test_p0_personal_memory_retrieval_and_write.py`: **7 passed, 0 failed** (Groups A–E + P0.1 Groups G–H).
- 16 core memory, retrieval, resolver, person isolation, identity, adaptive conversation, knowledge router, Tauri restoration, and local API suites: **195 passed, 0 failed** in `128.97s`.
- Frontend production build (`npm.cmd run build` -> `tsc && vite build`): **0 errors** (`dist/assets/index-BiaaoODS.js`).
- Tauri 2 release build (`cargo build --release --offline --features custom-protocol`): **0 errors** (`2m 33s`), reinstalled cleanly to `C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe`.

---

## 7. Live Verification Against Byte-Exact Production DB Clone & Gemma 4 E4B Full-VRAM

Executed through the real authenticated loopback HTTP/SSE server (`core/local_api_server.py`) using the exact `python_exe` and `project_root` from `C:\Users\muham\AppData\Local\CASSANDRA\cassandra_launcher.json` and real **Gemma 4 E4B Q4_K_M Full-VRAM** (`4,959 MiB` VRAM, `3,212–3,303 MiB` free RAM) against a byte-exact clone of `data/cassandra.db` (`sha256 = 1817781094a719911aaf925a21fada7ca8dc9cf64e869be69fd7336ab88cd2ad`), keeping production `data/cassandra.db` 100% unpolluted.

> **Important Honesty Distinction:** Deterministic resolver turns (`personal_fact_resolver`) and live Gemma 4 E4B LLM turns (`context_assembly_llm`) are reported strictly separately below.

### 7.1 Deterministic Resolver Path (`PersonalFactResolver`, No LLM Call) — **5/5 PASS**

| Query | Resolution Path | Retrieval Executed | Selected Keys | Write Status | Reply | Result |
|---|---|---:|---|---|---|---|
| `sebutin nama panjangku` | `personal_fact_resolver` | `true` | `profile.full_name` | `NO_CANDIDATE` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` | **PASS** (`485 ms`) |
| `Sebutkan nama panjangku.` | `personal_fact_resolver` | `true` | `profile.full_name` | `NO_CANDIDATE` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` | **PASS** (`452 ms`) |
| `Apa nama panjangku?` | `personal_fact_resolver` | `true` | `profile.full_name` | `NO_CANDIDATE` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` | **PASS** (`414 ms`) |
| `Siapa nama lengkapku?` | `personal_fact_resolver` | `true` | `profile.full_name` | `NO_CANDIDATE` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` | **PASS** (`417 ms`) |
| `Nama lengkapku siapa?` | `personal_fact_resolver` | `true` | `profile.full_name` | `NO_CANDIDATE` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` | **PASS** (`427 ms`) |

### 7.2 Live Gemma 4 E4B Q4_K_M Full-VRAM LLM Path (`context_assembly_llm`) — **4/4 PASS**

| Query | Detected Intent / Subject | Source Classes | Speed | Actual Gemma Reply | Cross-Subject Leakage | Result |
|---|---|---|---:|---|---|---|
| `Tolong jelaskan nama panjangku secara singkat ya.` | `profile.full_name` / `DEVICE_OWNER` | `PERSONAL_MEMORY` | `39.31 tok/s` | `Nama panjangmu adalah Muhamad Aris Setiawan.` | None (`UNNES` absent) | **PASS** |
| `Siapa nama panjang Cici?` | `profile.full_name` / `THIRD_PARTY_PERSON` | `PERSON_FACT`, `SOCIAL_MEMORY` | `39.83 tok/s` | `Nama lengkap Cici adalah Cinta Dina Puspita.` | None (`Aris`/`UDINUS` absent) | **PASS** |
| `Siapa nama lengkap Cici?` | `profile.full_name` / `THIRD_PARTY_PERSON` | `PERSON_FACT`, `SOCIAL_MEMORY` | `39.72 tok/s` | `Nama lengkap Cici itu Cinta Dina Puspita.` | None (`Aris`/`UDINUS` absent) | **PASS** |
| `Cici kuliah di mana dan jurusannya apa?` | `multi.education.institution+education.major` / `THIRD_PARTY_PERSON` | `PERSON_FACT`, `SOCIAL_MEMORY` | `39.71 tok/s` | `Cici kuliah di UNNES dengan program studi Kesehatan Masyarakat.` | None (`UDINUS`/`Bengkel Koding` absent) | **PASS** |

### 7.3 Automatic Write, Memory API & Cold-Restart Persistence — **3/3 PASS**

| Step | Action / Query | Path / Status | Observed Verification | Result |
|---|---|---|---|---|
| 1 (Boot 1) | `Hobiku bermain gitar akustik.` | `context_assembly_llm` · **`PERSISTED`** (`verified_in_db = true`, `persisted_keys = ['profile.hobbies']`) | `GET /v1/memory/items` immediately contains `profile.hobbies = bermain gitar akustik` (`40.32 tok/s`) | **PASS** |
| 2 (Shutdown 1) | Full server & `llama-server.exe` teardown | `orphan_llama_after_boot1 = 0` | Clean unload, 0 leftover processes | **PASS** |
| 3 (Cold Boot 2, `10.81 s`) | `Apa hobiku?` | `context_assembly_llm` · `profile.hobbies` (`PERSONAL_MEMORY`) | Gemma reply: `Hobi kamu adalah bermain gitar akustik.` (`39.22 tok/s`) · `GET /v1/memory/items` confirmed | **PASS** |
| 4 (Cold Boot 2) | `sebutin nama panjangku` | `personal_fact_resolver` · `PERSONAL_MEMORY` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` (`456 ms`) | **PASS** |

### 7.4 Guest / Conflicting Policy Label Semantics & Privacy Isolation — **3/3 PASS**

| Guest Mode Turn (`is_owner = false`) | `candidates_found` | `memory_operation_status` | DB Write / Owner Leak | Result |
|---|---:|---|---|---|
| `Halo, hari ini cuacanya cerah ya?` (plain chat) | `0` | **`NO_CANDIDATE`** (no misleading yellow privacy badge) | `0` writes / `false` | **PASS** |
| `Hobiku bermain catur.` (personal fact while guest) | `1` | **`REJECTED_BY_POLICY`** (accurate privacy block) | `0` writes / `false` (confirmed after `confirm_owner`) | **PASS** |

**Post-run hygiene:** `orphan_llama_after_boot2 = 0`; production `data/cassandra.db` SHA-256 unchanged (`1817781094a719911aaf925a21fada7ca8dc9cf64e869be69fd7336ab88cd2ad`); `PRAGMA integrity_check = ok`.

---

## 8. Manual Owner Acceptance Checklist (**PENDING ARIS'S CONFIRMATION**)

P0 / P0.1 will **NOT** be marked resolved until Aris personally opens the reinstalled `CASSANDRA.exe` (`C:\Users\muham\AppData\Local\CASSANDRA\CASSANDRA.exe`) and confirms every item below:

- [ ] **1.** Buka `CASSANDRA.exe` (dari shortcut Desktop / Start Menu) — pastikan badge speaker aktif adalah **Aris (Pemilik Perangkat)** dan model aktif **Gemma 4 E4B Q4_K_M Full-VRAM**.
- [ ] **2.** Kirim `sebutin nama panjangku` -> jawaban benar menyebut **`Muhamad Aris Setiawan`** (tanpa badge kuning palsu).
- [ ] **3.** Kirim `Siapa nama panjang Cici?` -> jawaban benar menyebut **`Cinta Dina Puspita`** tanpa mencampur fakta Aris.
- [ ] **4.** Kirim `Cici kuliah di mana dan jurusannya apa?` -> jawaban benar menyebut **`UNNES`** dan **`Kesehatan Masyarakat`**.
- [ ] **5.** Kirim `Hobiku bermain gitar akustik.` -> badge hijau **Tersimpan ke DB** muncul, dan fakta muncul di tab **Memory**.
- [ ] **6.** Tutup dan buka ulang `CASSANDRA.exe`, lalu tanya `Apa hobiku?` -> CASSANDRA tetap mengingat **`bermain gitar akustik`** (dan boleh dihapus lagi dari tab Memory setelah selesai uji coba).
- [ ] **7.** Pastikan percakapan biasa (baik sebagai Aris maupun saat menguji mode tamu/konflik dengan sapaan biasa) **tidak** memunculkan badge kuning `Tidak disimpan (kebijakan privasi)` kecuali ketika ada fakta personal yang memang diblokir kebijakan privasi.
