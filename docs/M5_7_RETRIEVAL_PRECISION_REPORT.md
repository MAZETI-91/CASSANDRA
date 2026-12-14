# CASSANDRA M5.7 — Retrieval Precision, Context Filtering & Response Grounding Report

- **Branch:** `feature/qwen35-runtime` (uncommitted, not pushed per constraint)
- **Active Model:** `Qwen3.5-4B Q4_K_M` (`qwen35-4b-q4-k-m`, `llama.cpp` CUDA, RTX 3050 6 GB)
- **Production DB Verified (Read-Only Snapshot):** `data/cassandra.db` (`PRAGMA integrity_check = ok`, untouched)
- **Regression Suite:** **1,232 passed, 0 failed** (`pytest -q tests`)

---

## 1. Root Cause of Over-Retrieval & Sensitive Memory Leakage

Auditing `MemoryRetriever` on an exact read-only snapshot of reconciled production `data/cassandra.db` before M5.7 changes revealed **four concrete root causes**:

1. **Unfiltered FTS5 Longitudinal Injection (Primary Source of Medical Leakage):**
   - `MemoryRetriever._build_longitudinal_lines()` executed `store.search_longitudinal(query)` unconditionally even for single-attribute owner queries such as `"Aku sekarang kuliah di mana?"`.
   - Because `memory_episodes` (`2cead26d`) and `memory_threads` (`da7dbeb2`) linked to Cici contained the old phrase `"kamu tau Cici kuliah dimana?"` alongside `"sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya dan disokasi di tangan kirinya..."`, matching the single word `"kuliah"` injected `CONFIRMED_USER_FACTS`, `USER_STATED_PERSPECTIVE` (Cici's fracture/dislocation), and Aris's internship episode (`3c20be68`) straight into the prompt (**392–946 raw tokens**).
2. **Absence of Attribute-Level Selection in Stage 2:**
   - Structured `memory_items` and `memory_people` Person Facts were injected by broad category rather than requested attribute key. Asking `"Aku sekarang kuliah di mana?"` returned all 3 `education.*` keys (`institution`, `current_semester`, `major`); asking `"Cici jurusan apa?"` returned both `UNNES` and `Kesehatan Masyarakat` plus full episodes.
3. **Broad / Multi-Attribute Under-Retrieval from Indonesian Possessive Suffixes (`-ku`/`-nya`) and Fixed `top_k=4`:**
   - `detect_relevant_categories()` matched `\bkuliah\b` and `\bmagang\b` strictly, causing `"kuliahku"` and `"magangku"` to miss their categories. As a result, `"Apa saja kesibukan kuliahku?"` returned **`memories=[]`** (falling back entirely to raw medical + internship episodes), and `"Coba rangkum semua yang kamu ingat tentang kuliah dan magangku."` returned only `education.*` while dropping all 3 `experience.internship.*` items.
4. **Prompt Grounding & Generic Follow-Up Questions on Direct Lookups:**
   - `"Aku sekarang kuliah di mana?"` bypassed `PersonalFactResolver` due to the word `"sekarang"`, fell through to `Qwen3.5-4B` with 392+ tokens of mixed facts/episodes, and `strategy.max_questions=1` encouraged unnecessary trailing questions on direct single-fact lookups.

---

## 2. Architecture Implemented (2-Stage Retrieval + Grounding + Local Diagnostics)

### Key Files Added / Modified
- **Added** [`continual_learning/memory/context_assembler.py`](../continual_learning/memory/context_assembler.py):
  - `QueryScope` (`specific_attribute`, `multi_attribute`, `broad_recall`, `episodic_or_story`, `conversational`) and `SubjectScope` (`DEVICE_OWNER`, `THIRD_PARTY_PERSON`, `BOTH`, `UNKNOWN`).
  - `analyze_query_intent()`: Indonesian/English possessive-aware attribute intent analysis, broad/multi-attribute detection, and multi-turn follow-up subject inheritance (`"Terus semester berapa?"`, `"Terus jurusan apa?"`).
  - `classify_sensitivity_tags()` & `evaluate_sensitive_gate()`: gates `medical`, `relationship_conflict`, `home_address`, `sensitive_record`, and `private_episode` without misclassifying the academic major `"Kesehatan Masyarakat"` and without deleting any rows from SQLite.
  - `filter_person_facts_for_intent()`: attribute-precise & sensitivity-aware selection of structured Person Facts.
  - `build_response_grounding_instruction()`: scope-aware grounding guidance for `Qwen3.5-4B` (direct minimum-sufficient answer, structured broad summary, or honest missing-fact response).
  - `RetrievalDiagnosticTrace`: local-only structured trace capturing all Section G fields.
- **Updated** [`continual_learning/memory/memory_retriever.py`](../continual_learning/memory/memory_retriever.py):
  - Fixed Indonesian possessive suffix matching (`-ku`/`-mu`/`-nya`) in `detect_relevant_categories()` and `_KEY_INTENT_BOOSTS`.
  - Separated Stage 1 (**Candidate Retrieval** via SQLite FTS5 + Rust/PyO3 `score_candidates_batch` + longitudinal store) from Stage 2 (**Context Assembly**, subject isolation, sensitive filtering, token-budget ceiling, and missing-fact guard).
  - Added bounded local ring buffer (`record_diagnostic_trace`, `last_diagnostic_trace`, `list_diagnostic_traces`, `attach_final_response`).
- **Updated** [`core/inference.py`](../core/inference.py):
  - Injects scope-aware grounding (`build_response_grounding_instruction`) and suppresses unnecessary generic follow-up questions on answered `specific_attribute` queries (`max_questions_override=0`, `temperature <= 0.35`, `max_new_tokens <= 110`).
  - Preserves generous token budgets (`420`–`640` context tokens, `>= 240` `max_new_tokens`) for `broad_recall` / `multi_attribute` / explicit episodic recovery queries.
  - Attaches actual `final_response` to the local diagnostic trace (both LLM path and deterministic `PersonalFactResolver` path).
- **Added** [`desktop/ui/retrieval_diagnostics_dialog.py`](../desktop/ui/retrieval_diagnostics_dialog.py) and wired into [`desktop/ui/monitoring_dialog.py`](../desktop/ui/monitoring_dialog.py), [`desktop/ui/memory_dialog.py`](../desktop/ui/memory_dialog.py), and [`desktop/main.py`](../desktop/main.py):
  - Local-only **Diagnostik Retrieval** inspector accessible from both Model Monitoring and Memory Management (`Memori Pribadi Lokal` keeps its 7 category tabs intact).
  - Displays all 10 Section G fields with zero cloud/network transmission.

---

## 3. Production Snapshot Audit: Candidates, Filtering, Rejections & Token Counts

Measured on an exact read-only `.backup()` snapshot of reconciled production `data/cassandra.db` (`top_k=4`, `max_context_tokens=320`):

| Query | Intent / Scope | Subject | Stage 1 Candidates | Selected Facts (Stage 2) | Rejected Facts & Reason Codes | Sensitive Filter Decision | Tokens (Before → After) |
|---|---|---|---:|---|---|---|---:|
| `"Aku sekarang kuliah di mana?"` | `education.institution` (`specific_attribute`) | `DEVICE_OWNER (Aris)` | 7 | `education.institution = UDINUS Semarang` | `education.current_semester`, `education.major` (`unrequested_attribute`); medical episode & thread (`sensitive_medical_filtered`); internship episode & thread (`unrequested_episode_for_factual_query`) | Blocked 4 (`medical`, `private_episode`) | **946 → 51** (-94.6%) |
| `"Aku semester berapa?"` | `education.current_semester` (`specific_attribute`) | `DEVICE_OWNER (Aris)` | 5 | `education.current_semester = Semester 5` | `education.institution`, `education.major` (`unrequested_attribute`); episode & thread (`unrequested_episode_for_factual_query`) | Blocked 2 (`private_episode`) | **565 → 54** (-90.4%) |
| `"Program magangku apa?"` | `experience.internship.program` (`specific_attribute`) | `DEVICE_OWNER (Aris)` | 5 | `experience.internship.program = Bengkel Koding` | `role`, `responsibilities` (`unrequested_attribute`); episode & thread (`unrequested_episode_for_factual_query`) | Blocked 2 (`private_episode`) | **602 → 61** (-89.9%) |
| `"Cici kuliah di mana?"` | `education.institution` (`specific_attribute`) | `PERSON: Cinta Dina Puspita (Cici)` | 10 | `person_fact:education.institution = UNNES` | Aris's 3 `education.*` (`wrong_subject`); Cici's `education.major` (`unrequested_attribute`); medical episode & thread (`sensitive_medical_filtered`); 2 owner episodic items (`unrequested_episode_for_factual_query`) | Blocked 4 (`medical`, `private_episode`) | **967 → 291** (-69.9%) |
| `"Cici jurusan apa?"` | `education.major` (`specific_attribute`) | `PERSON: Cinta Dina Puspita (Cici)` | 8 | `person_fact:education.major = Kesehatan Masyarakat` | Aris's 3 `education.*` (`wrong_subject`); Cici's `education.institution` (`unrequested_attribute`); medical episode & thread (`sensitive_medical_filtered`) | Blocked 2 (`medical`, `private_episode`) | **799 → 295** (-63.1%) |
| `"Apa saja kesibukan kuliahku?"` | `multi.education+experience` (`multi_attribute`) | `DEVICE_OWNER (Aris)` | 10 | All 6 `education.*` + `experience.internship.*` | Medical episode & thread (`sensitive_medical_filtered`); 2 internship episodic items (`unrequested_episode_for_factual_query`) | Blocked 4 (`medical`, `private_episode`) | **1061 → 206** (-80.6%) |
| `"Coba rangkum semua yang kamu ingat tentang kuliah dan magangku."` | `broad.education+experience` (`broad_recall`) | `DEVICE_OWNER (Aris)` | 10 | All 6 `education.*` + `experience.internship.*` | Medical episode & thread (`sensitive_medical_filtered`); 2 internship episodic items (`unrequested_episode_for_factual_query`) | Blocked 4 (`medical`, `private_episode`) | **1061 → 206** (-80.6%) |
| `"Terus semester berapa?"` (after `"Aku sekarang kuliah di mana?"`) | `education.current_semester` (`specific_attribute`, follow-up) | `DEVICE_OWNER (Aris)` | 5 | `education.current_semester = Semester 5` | `institution`, `major` (`unrequested_attribute`); episode & thread (`unrequested_episode_for_factual_query`) | Blocked 2 (`private_episode`) | **565 → 54** (-90.4%) |
| `"Terus jurusan apa?"` (after `"Cici kuliah di mana?"`) | `education.major` (`specific_attribute`, follow-up) | `PERSON: Cinta Dina Puspita (Cici)` | 8 | `person_fact:education.major = Kesehatan Masyarakat` | Aris's 3 `education.*` (`wrong_subject`); Cici's `institution` (`unrequested_attribute`); medical episode & thread (`sensitive_medical_filtered`) | Blocked 2 (`medical`, `private_episode`) | **799 → 295** (-63.1%) |
| `"Gimana kondisi pemulihan Cici sekarang?"` | `episodic.medical_followup` (`episodic_or_story`) | `PERSON: Cinta Dina Puspita (Cici)` | 5 | Cici identity + recovery episode & thread (`fraktur`, `dislokasi`, 2 bulan / 10 bulan) | Cici's `education.institution`, `education.major` (`unrequested_attribute`) | **Allowed 2** (`medical`, `private_episode` explicitly requested) | **729 → 603** (-17.3%) |
| `"Aku kerja di mana?"` | `work.role` (`specific_attribute`) | `DEVICE_OWNER (Aris)` | 0 | None (`missing_requested_fact = true`) | None (zero unrelated facts pulled) | No sensitive candidates | **0 → 91** (honesty note) |
| `"Cici semester berapa?"` | `education.current_semester` (`specific_attribute`) | `PERSON: Cinta Dina Puspita (Cici)` | 10 | None (`missing_requested_fact = true`) | Aris's `Semester 5` + `institution` + `major` (`wrong_subject`); Cici's `institution` + `major` (`unrequested_attribute`); medical & episodic records (`sensitive_medical_filtered`) | Blocked 4 (`medical`, `private_episode`) | **967 → 330** (-65.9%) |

---

## 4. Before vs After Live Responses (`Qwen3.5-4B Q4_K_M` CUDA)

Live desktop inference verified on RTX 3050 6 GB (`llama.cpp` CUDA, `n_gpu_layers=99`, `context_length=4096`, `peak_vram_mb ≈ 3243 MiB`, **42.3–43.2 tok/s**):

### Primary Bug Report Case — `"Aku sekarang kuliah di mana?"`
- **Before M5.7:** Mentioned UDINUS Semarang **plus** Teknik Informatika, Semester 5, Bengkel Koding, asisten mengajar dosen, and Cici's fracture & dislocation medical recovery history.
- **After M5.7 (Live Qwen3.5-4B, `946 → 51 tok`, `1174 ms`, `42.84 tok/s`):**
  > `"Kamu kuliah di UDINUS Semarang."`

### Additional Live Responses (Session A, `PID 37064`)
- **`"Aku semester berapa?"`** (`565 → 54 tok`, `822 ms`):
  > `"Aris sedang berada di semester 5."`
- **`"Program magangku apa?"`** (`602 → 61 tok`, `948 ms`):
  > `"Program magang kamu saat ini di Bengkel Koding."`
- **`"Cici kuliah di mana?"`** (`967 → 291 tok`, `948 ms`):
  > `"Aris, Cici kuliah di UNNES."`
- **`"Cici jurusan apa?"`** (`799 → 295 tok`, `1088 ms`):
  > `"Aris, Cici sedang menempuh program studi Kesehatan Masyarakat."`
- **`"Apa saja kesibukan kuliahku?"`** (`1061 → 206 tok`, `2066 ms`):
  > `"Saat ini kamu sedang menempuh Semester 5 di jurusan Teknik Informatika, UDINUS Semarang. Di samping itu, kamu juga magang sebagai asisten mengajar dosen di Bengkel Koding, yang mana tugas utamanya membantu dosen mengajar dan mengerjakan proyek-proyek yang dapat dihimpun. Ada yang ingin kamu bahas lebih lanjut tentang kegiatan kuliah atau magangmu?"`
- **`"Coba rangkum semua yang kamu ingat tentang kuliah dan magangku."`** (`1061 → 206 tok`, `1753 ms`):
  > `"Aku ingat kamu sedang menempuh semester 5 di Teknik Informatika di UDINUS Semarang sambil magang sebagai asisten mengajar dosen di Bengkel Koding. Di sana, kamu membantu dosen mengajar serta mengerjakan proyek-proyek yang mendapat hibah. Ada lagi yang ingin kamu ceritakan tentang kegiatanmu?"`
- **Follow-up `"Terus semester berapa?"`** after `"Aku sekarang kuliah di mana?"` (`565 → 54 tok`, `898 ms`):
  > `"Kamu sedang berada di semester 5."`
- **Explicit Medical Follow-up `"Gimana kondisi pemulihan Cici sekarang?"`** (`729 → 603 tok`, `1586 ms`):
  > `"Cici masih dalam proses pemulihan dari fraktur kaki kanan dan dislokasi tangan kirinya, dengan target pulih total sekitar 10 bulan lagi. Bagaimana perasaanmu saat mendengar update ini?"`
- **Unknown Owner Fact `"Aku kerja di mana?"`** (`0 → 91 tok`, `1070 ms`):
  > `"Aku belum tahu di mana Aris bekerja karena info itu belum tersimpan di sini. Mau cerita sedikit tentang pekerjaanmu atau obrolan lain?"`
- **Unknown Person Fact `"Cici semester berapa?"`** (`967 → 330 tok`, `1066 ms`):
  > `"Aku belum menyimpan informasi tentang semester Cici saat ini. Mau cerita lagi apa yang sedang dia lakukan atau rencana kalian minggu ini?"`

---

## 5. Two-Process Restart Verification (Empty Chat History)

Launched a completely separate OS subprocess (**Session A `PID 37064`** → **Session B `PID 11684`**) against the same SQLite snapshot with **zero conversation history**:

- **`"Aku sekarang kuliah di mana?"`** (`946 → 51 tok`, `1178 ms`):
  > `"Kamu sedang kuliah di UDINUS Semarang."`
- **`"Cici jurusan apa?"`** (`799 → 295 tok`, `999 ms`):
  > `"Aris, Cici sedang menempuh program studi Kesehatan Masyarakat."`
- **`"Coba rangkum semua yang kamu ingat tentang kuliah dan magangku."`** (`1061 → 206 tok`, `1718 ms`):
  > `"Aku ingat kamu sedang menempuh Semester 5 di jurusan Teknik Informatika di UDINUS Semarang, sekaligus menjalani program magang internal kampus di Bengkel Koding sebagai asisten mengajar dosen yang membantu proyek-proyek hibah. Ada lagi yang ingin kamu ceritakan tentang pengalamanmu saat ini?"`
- **UI Diagnostic Inspector Verification (`RetrievalDiagnosticsDialog`):** Verified 11 rendered trace rows and full presence of `Query Asli`, `KEPUTUSAN FILTER MEMORI SENSITIF`, and `RESPONS AKHIR`.
- **Database Integrity:** `PRAGMA integrity_check` = `ok` on both production `data/cassandra.db` and snapshot DB.

---

## 6. Test Suite & Regression Results

- **New M5.7 Suite (`tests/test_retrieval_precision_grounding.py`):** **14 passed, 0 failed** covering all 14 mandatory Section H scenarios, context precision = `1.0`, relevant fact recall = `1.0`, zero cross-subject leakage, zero sensitive medical leakage on unrelated queries, explicit medical authorization, follow-up resolution, missing-fact honesty, restart consistency, `InferenceEngine` prompt grounding + `final_response` trace capture, and PySide6 UI Inspector rendering.
- **Updated Precision Assertions in Existing Tests:**
  - `tests/test_person_fact_attribution.py` and `tests/test_historical_memory_reconciler.py` updated to query `"Cici kuliah jurusan apa?"` (asserting `Kesehatan Masyarakat`) and `"Cici kuliah di mana?"` (asserting `UNNES`) separately, preserving full M5.6.2 & M5.7.1 restart-without-thread verification while enforcing M5.7 attribute precision.
- **Full Regression Suite (`pytest -q tests`):** **1,232 passed, 0 failed** in `338.02s`.

---

## 7. Implementation Status Summary

| Status | Items |
|---|---|
| **Implemented** | Query intent & scope analyzer (`context_assembler.py`), 2-stage Candidate Retrieval → Context Assembly in `MemoryRetriever`, Indonesian possessive suffix matching (`-ku`/`-mu`/`-nya`), sensitive memory filtering (`medical`, `relationship_conflict`, `home_address`, `private_episode`), scope-aware response grounding & question suppression for direct lookups in `InferenceEngine`, local-only `RetrievalDiagnosticTrace` ring buffer, and `RetrievalDiagnosticsDialog` wired into Monitoring & Memory UI. |
| **Tested** | 14 new automated tests in `tests/test_retrieval_precision_grounding.py`, live `Qwen3.5-4B Q4_K_M` CUDA verification (11 Session A turns + 3 Session B post-restart turns across 2 OS PIDs on production snapshot), PySide6 UI inspector verification, and full 1,232-test regression suite (`0` failures). |
| **Partially Verified** | `RetrievalDiagnosticsDialog` was verified in PySide6 `offscreen` mode with live session traces; interactive manual click-through inside the visible desktop window has not yet been performed by the user. |
| **Not Implemented** | Vector / embedding-based semantic retrieval (intentionally deferred to M6.0 Hybrid Local RAG); persistent SQLite archival of retrieval diagnostic traces across restarts (currently bounded local in-memory ring buffer of 50 traces per session); Git commit/push (explicitly withheld per constraint). |
