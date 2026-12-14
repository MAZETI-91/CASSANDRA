# CASSANDRA M5.3.2 — Critical Memory Reliability & Episodic Recall Report

- **Branch**: `feature/qwen35-runtime`
- **Runtime**: Python 3.13.17 · Qwen3.5-2B Q4_K_M (`llama.cpp` CUDA, RTX 3050 6 GB) · SQLite (Schema v3) · Native Rust PyO3 Lexical Scorer (`rust_backend_mode: "auto"`, active = `rust`)
- **Status**: **COMPLETE & LIVE-VERIFIED** — 154/154 automated tests passing, 6/6 live Qwen3.5-2B cross-session recall checks passing, production `data/cassandra.db` intact.

---

## 1. Root Cause of the Original Failure

End-to-end forensic auditing of the memory lifecycle uncovered **five concrete failure points** that caused an explicitly requested personal story to be dropped and invisible in Memory Monitoring:

1. **Missing Explicit Story Save Intent (`continual_learning/memory/memory_extractor.py`)**:
   - `_EXPLICIT_SAVE_INTENT_RE` was only wired for sensitive home addresses — never for episodic stories.
   - Section `3C` only persisted an episode if the utterance matched 6 narrow keyword rules (`relationship_conflict`, `academic_challenge`, `work_challenge`, `achievement`, `family_event`, `personal_decision`) or referenced a previously known person with `>= 8` words. Personal self-doubt stories (*"Aku sebenarnya sering ragu sama kemampuan diriku sendiri"*) and explicit save instructions (*"Tolong simpan cerita penting ini agar bisa kita lanjutkan nanti"*) matched none of those rules and were silently dropped (`status = "no_candidates"`).
2. **Missing Multi-Turn Context in `MemoryExtractor.process_turn()` (`desktop/main.py` & `memory_extractor.py`)**:
   - `process_turn()` only received the current single `user_message`. When a user told a story in Turn 1 and said *"Tolong simpan cerita ini agar bisa kita lanjutkan nanti"* in Turn 2, the extractor had zero access to Turn 1's narrative.
3. **Asynchronous Post-Reply Extraction Allowed Unverified Confirmations (`core/inference.py`)**:
   - Because extraction ran only *after* `generate_reply()`, Qwen3.5-2B could reply *"Baik, sudah aku simpan"* before SQLite even attempted to extract or commit the episode.
4. **Silent Persistence Error Swallowing & No Write-State Audit Trail (`memory_extractor.py` & `memory_manager.py`)**:
   - `record_episode` / `upsert_thread` exceptions were caught at `logger.debug(...)` with no `memory_write_events` audit table and no explicit `received → extracting → policy_checked → saving → committed` / `policy_rejected` / `persistence_failed` states.
5. **Cross-Session Continuation Retrieval & UI Visibility Gaps (`memory_retriever.py`, `longitudinal_memory.py`, `desktop/ui/memory_dialog.py`)**:
   - Indonesian morphological inflections (e.g., `keraguanku` vs `ragu`, `ceritain` vs `cerita`) missed FTS5 prefix queries.
   - Generic continuation cues (*"Aku mau lanjut cerita yang kemarin"*) did not disambiguate when 2+ ongoing threads existed, and Tab 3 of Memory Monitoring lacked search/status filters, linked thread display, and write-state persistence verification.

---

## 2. Exact Pipeline Stages Where the Failure Occurred

```text
User Message (Turn 1: story, Turn 2: "Simpan cerita ini...")
  └─▶ Save Intent Detection       [MISSED: only checked for addresses]
  └─▶ Memory Extraction           [DROPPED: no multi-turn context + narrow 6-topic regex]
  └─▶ SQLite Persistence          [NEVER REACHED; exceptions swallowed at debug]
  └─▶ Model Response              [UNVERIFIED: replied before SQLite commit]
  └─▶ Memory Monitoring UI        [EMPTY: 0 episodes, no write-state audit]
  └─▶ Cross-Session Retrieval     [MISSED: morphological mismatch & no multi-thread clarification]
```

---

## 3. Changed Architecture & Files

| File | Key Changes |
| --- | --- |
| `continual_learning/memory/memory_manager.py` | Non-destructive schema v3 migration (`memory_episodes` additive columns + `memory_write_events` audit table), `record_write_event()`, `list_write_events()`. |
| `continual_learning/memory/longitudinal_memory.py` | Extended `EpisodeRecord`, idempotent `record_episode()` (`idempotency_key`), `link_episode_to_thread()`, Indonesian stem expansion (`_expand_indonesian_stems`), and Rust-accelerated batch lexical fallback inside `search_longitudinal()`. |
| `continual_learning/memory/memory_extractor.py` | Added `detect_explicit_story_save_intent()`, `detect_explicit_story_forget_intent()`, `personal_self_doubt` & `personal_reflection` topic rules, multi-turn `recent_user_messages` recovery, high-priority explicit save over passive pause, and full write-state lifecycle tracking. |
| `continual_learning/memory/memory_retriever.py` | Expanded `_EPISODE_RECALL_CUE_RE`, added multi-thread disambiguation clarification, and added empty-memory honesty guard. |
| `core/inference.py` | Added synchronous pre-reply commit for explicit story save/forget instructions so Qwen3.5-2B receives verified persistence status (`COMMITTED` / `POLICY_REJECTED` / `FAILED`) before replying. |
| `desktop/main.py` | Propagated `recent_user_messages` into `enqueue_memory_extraction()` → `run_memory_extraction()`; prevented low-RAM passive defer from dropping explicit user save requests. |
| `desktop/ui/memory_dialog.py` | Upgraded Tab 3 (*Cerita Penting*) with search bar, status filter, 7-column table (including Linked Thread & Persistence Status), and a live **Verifikasi Persistensi Terakhir** (`memory_write_events`) table. |
| `tests/test_episodic_memory_reliability.py` | 17 automated tests covering explicit save, cross-session recall, idempotency, policy rejection, corrections, resolution, forget, multi-thread clarification, honesty guard, Rust backend, and Monitoring UI. |
| `scripts/evaluate_m532_cross_session_live.py` | Live Qwen3.5-2B CUDA cross-session evaluation harness (Session A → Session B with zero raw history). |

---

## 4. Explicit Save Intent Behavior

- Recognizes natural Indonesian/English save instructions (`"Ingat cerita ini"`, `"Simpan cerita penting ini"`, `"Aku ingin kamu mengingat hal ini"`, `"Tolong simpan ini agar bisa kita lanjutkan nanti"`, `"Kita lanjutkan pembahasan ini di sesi berikutnya"`, `"Ini penting buatku, jangan sampai lupa"`).
- Takes **high priority** over passive extraction thresholds and passive auto-memory pause, while strictly preserving `MemoryPolicy` hard safety prohibitions (credentials, financial IDs, clinical diagnoses, trauma/crisis).
- Recovers preceding user story turns from `recent_user_messages` when the save instruction itself is a short meta-command.
- Commits synchronously in `InferenceEngine` before reply generation so confirmation is only given after SQLite commit succeeds.

---

## 5. Episodic Memory Implementation

Non-destructive v3 columns added to `memory_episodes`:
- `extraction_provenance` (`explicit_user_save`, `automatic`, `manual_ui`)
- `requested_continuation` (explicit user continuation note)
- `linked_thread_id` (foreign-key-like link to `memory_threads.thread_id`)
- `persistence_status` (`committed`)
- `idempotency_key` (prevents duplicate episodes on retries or sync+async double-processing)
- `resolution_state` (`unresolved`, `active`, `resolved`, `archived`)

---

## 6. Ongoing Thread Implementation

- Every explicitly saved story creates or updates an ongoing thread in `memory_threads` and links `episode.linked_thread_id = thread.thread_id`.
- Preserves topic, title, `last_known_context`, `already_explained`, `user_preference_mode` (`listening_only` / `seeking_advice` / `unspecified`), and `sensitive_for_greeting`.
- Supports explicit resolution (*"sudah selesai / baikan"*) and explicit forgetting (*"lupakan cerita soal ..."*).

---

## 7. Persistence & Transaction Verification

- Every episodic write transitions explicitly through `memory_write_events`:
  - Success path: `received → extracting → policy_checked → saving → committed`
  - Failure paths: `extraction_failed`, `policy_rejected`, `persistence_failed`, `cancelled`
- SQLite WAL transactions commit atomically; exceptions are logged and persisted as `persistence_failed` instead of being swallowed.
- Production `data/cassandra.db` remains untouched (`PRAGMA integrity_check = ok`, 3 `memory_items` preserved).

---

## 8. Monitoring UI Changes

`desktop/ui/memory_dialog.py` retains all 6 categories (*1. Profil Saya*, *2. Orang yang Kusebut*, *3. Cerita Penting*, *4. Topik Berjalan*, *5. Preferensi Pribadi*, *6. Informasi Sensitif*) and upgrades Tab 3 with:
- Real-time search box and status filter (`Semua Status`, `Aktif / Belum Selesai`, `Selesai`, `Diarsipkan`).
- 7 columns: `Tanggal`, `Topik`, `Ringkasan Cerita`, `Orang Terkait`, `Thread Terkait`, `Status`, `Persistensi`.
- Live **Verifikasi Persistensi Terakhir** table displaying `committed`, `policy_rejected`, and `persistence_failed` events with reasons (metadata only, zero raw conversation dumps).

---

## 9. Cross-Session Test Evidence

Full details in `docs/M5_3_2_CROSS_SESSION_EVALUATION.md`:
- **Automated suite**: `154 passed in 20.24s` (all M1–M5.3.2 tests, 0 failures).
- **Live Qwen3.5-2B CUDA cross-session test**: **6/6 checks PASSED** (`data/evaluations/m532_cross_session_live_results.json`) — Session A saved the self-doubt story with `state_history = [received, extracting, policy_checked, saving, committed]`, and Session B (brand-new `MemoryManager`, `MemoryRetriever`, `InferenceEngine`, zero Session A raw history) recalled the story accurately on both `"Aku mau lanjut cerita yang kemarin."` (`807.6 ms`) and `"Ingat nggak soal keraguanku?"` (`725.4 ms`).

---

## 10. Rust / Python Backend Verification

- `get_memory_backend_diagnostics()` confirms `configured_mode: "auto"`, **`active_backend: "rust"`**, `rust_available: true`, `self_check_passed: true`, `load_error: null`.
- `LongitudinalMemoryStore.search_longitudinal()` now leverages `get_memory_scoring_backend().score_candidates_batch(...)` (native Rust PyO3) as its morphological lexical scoring fallback while keeping pure Python fallback intact.

---

## 11. Privacy Safeguards

- Local-first SQLite only; zero personal memories sent to Exa Search or cloud APIs.
- Hard `MemoryPolicy` blocks remain enforced even on explicit save requests (verified: password save attempt transitions to `policy_rejected` with `reason_code = prohibited_credentials` and 0 rows written to `memory_episodes`).
- DPAPI-backed sensitive vault and third-party minimization remain intact.

---

## 12. Known Limitations

1. **First-person pronoun echo in 2B model**: Because episode summaries preserve the user's own phrasing (e.g., *"kemampuan diriku sendiri"*), Qwen3.5-2B occasionally echoes *"diriku"* instead of converting to *"dirimu"* when recalling the story. Converting stored episode summaries to third-person framing (*"Pengguna merasa ragu terhadap kemampuan dirinya sendiri"*) is a clean future polish.
2. **Dynamic opening greeting variance**: On a 2B model, free-form LLM session-opening greetings can occasionally drift from the ongoing thread summary unless tightly template-anchored; deterministic fallback greeting remains reliable.
