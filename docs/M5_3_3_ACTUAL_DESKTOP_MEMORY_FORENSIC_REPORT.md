# CASSANDRA M5.3.3 — Actual Desktop Memory Forensic Debugging Report

- **Branch**: `feature/qwen35-runtime` (base commit `7c4761e`)
- **Runtime**: Python 3.13.17 · PySide6 6.12.0 · Qwen3.5-2B Q4_K_M (`llama.cpp` CUDA, RTX 3050 6 GB) · SQLite Schema v3 · Native Rust PyO3 (`rust_backend_mode: "auto"`, `active_backend: "rust"`)
- **Status**: **RESOLVED & VERIFIED IN REAL 2-PROCESS DESKTOP GUI** — 9/9 live 2-process PySide6 forensic checks passed, full regression suite passed, production `data/cassandra.db` intact.

---

## 1. Actual Desktop Execution Path

Traced directly through the live PySide6 desktop runtime (`desktop/main.py`, `desktop/ui/chat_panel.py`, `core/inference.py`, `desktop/ui/memory_dialog.py`):

1. **Save Path (Session A)**:
   `ChatPanel.submit_text()` → `message_submitted(cleaned, prior_history)` → `ChatSessionController._on_message_submitted()` (caches `_last_submitted_user_history`, queues `("generate", user_message, history_copy)`) → `InferenceWorker` (native Python `threading.Thread`) → `InferenceEngine.generate_reply()` → `_run_llama_cpp_locked()` → synchronous pre-commit (`detect_explicit_story_save_intent()` → `MemoryExtractor.process_turn(recent_user_messages=...)` → `MemoryPolicy` → `LongitudinalMemoryStore.record_episode()` + `upsert_thread()` + `link_episode_to_thread()` → SQLite WAL commit + `memory_write_events`) → `emit_memory_trace_event(stage="save")` → `Qwen3.5-2B` reply grounded on verified `COMMITTED` status → post-turn FIFO worker extraction (idempotent) → `controller.memory_updated` auto-refreshes `MemoryManagementDialog` if visible.
2. **Cross-Session Continuation Path (Session B, fresh OS process, 0 Session A history)**:
   `ChatPanel.submit_text()` (`prior_history == []`) → `InferenceEngine.generate_reply()` → `MemoryRetriever.retrieve()` → `LongitudinalMemoryStore.search_longitudinal()` (FTS5 + Indonesian stem expansion + Rust PyO3 `score_candidates_batch`) + continuation cue fallback → `emit_memory_trace_event(stage="retrieve")` → `PromptManager` injects normalized third-person episode summary & ongoing thread + anti-distortion grounding rules → `Qwen3.5-2B` generates accurate continuation reply.

---

## 2. Database Path & Production Metadata Verification

- **Production DB metadata audit (read-only, zero private content logged)**:
  - Resolved path: `D:\Experiment Area\Project\CASSANDRA\data\cassandra.db`
  - `PRAGMA integrity_check`: `ok`
  - Schema version: `3` (confirmed desktop app was running M5.3.2 code)
  - Counts during failure investigation: `memory_items = 3`, `memory_episodes = 0`, `memory_threads = 0`, `memory_write_events = 0`, `memory_extraction_events = 99`
  - Last 10 desktop turns (`2026-12-11T01:43Z – 01:50Z` / `08:43–08:50 WIB`): **10/10** logged `extraction_method = "rule_structured"`, `status = "no_candidates"`, `candidates_found = 0`, `rejected_policy_count = 0`, `error_type = null`.
- **Desktop GUI DB identity verification (2-process test)**:
  - `MemoryManager.db_path.resolve()` == `MemoryManagementDialog._manager.db_path.resolve()` (`db_paths_match: true`) across both Session A (`PID 29972`) and Session B (`PID 18148`).

---

## 3. Diagnostic Trace — Real Desktop Save Operation (Session A, PID 29972)

Recorded via `core/memory_diagnostics.py` (`data/evaluations/m533_desktop_e2e_forensic_results.json`, metadata only):

```json
{
  "timestamp": "2026-12-11T02:27:06.710+00:00",
  "stage": "save",
  "request_id": "1e1bee1b-9091-4d2a-b12b-a2bfa6ae5a71",
  "db_path_id": "C:\\Users\\muham\\AppData\\Local\\Temp\\cassandra_m533_e2e_js5eebsq\\desktop_e2e.db",
  "extraction_trigger": "sync_explicit_precommit",
  "explicit_save_detected": true,
  "preceding_user_messages_recovered": 1,
  "episodic_candidates_created": 1,
  "policy_result": "allowed",
  "write_state": "committed",
  "transaction_committed": true,
  "created_episode_id": "3b81e28d-47a9-4556-87b8-336696219f6e",
  "linked_thread_id": "89b19120-a6b4-4ab7-9b57-f10fa020f1d8"
}
```

---

## 4. Diagnostic Trace — New-Session Retrieval (Session B, PID 18148, 0 Raw History)

```json
{
  "timestamp": "2026-12-11T02:27:17.861+00:00",
  "stage": "retrieve",
  "request_id": "0c70b2e7-6bc9-4d33-a182-b94fb67d271c",
  "db_path_id": "C:\\Users\\muham\\AppData\\Local\\Temp\\cassandra_m533_e2e_js5eebsq\\desktop_e2e.db",
  "retrieval_query_category": [],
  "retrieved_episode_ids": [
    "3b81e28d-47a9-4556-87b8-336696219f6e"
  ],
  "episode_context_injected": true
}
```

---

## 5. Exact Root Causes Identified (Separated by Failure Category)

Production DB forensics immediately **ruled out** Categories A (GUI routing), D (MemoryPolicy rejection: `0`), F (SQLite error: `null`), and G (DB path mismatch: schema v3 & 10 turns logged to same DB), and pinpointed **five real root causes**:

1. **Category B — Explicit Save Intent Detection Failure**: M5.3.2's `_EXPLICIT_STORY_SAVE_PATTERNS` only matched rigid templates (`"simpan cerita ini"`) and missed natural Indonesian phrasing (`"tolong simpan ya"`, `"simpan dulu ya"`, `"simpan ke memori"`, `"diingat ya"`, `"jangan lupa ya"`, `"nanti kita bahas lagi"`, `"besok kita lanjut"`, `"save dulu"`).
2. **Category C — Multi-Turn Story Context Recovery Threshold Too Strict**: M5.3.2 only recovered prior user turns if `len(meta_stripped.split()) < 6`, so natural multi-turn save turns like *"Nah itu tadi yang bikin aku kepikiran terus, tolong simpan ya biar nanti kita bisa lanjut bahas lagi"* (8 non-meta words) skipped recovering Turn 1's actual story.
3. **Category E — Passive Episodic Extraction Too Narrow**: Substantive first-person personal narratives (`>= 14 words`) that did not contain one of 8 narrow keywords produced `detected_topic = None` (`no_candidates`), explaining why all 10 real desktop turns resulted in `0` episodes and `0` write events.
4. **Category K — Model Perspective Confusion & Timeline Distortion**: Storing raw first-person summaries (*"kemampuan diriku sendiri"*) caused Qwen3.5-2B to echo *"kemampuan diriku"* (confusing user's perspective with CASSANDRA's) and fabricate timelines (*"sejak lama"*).
5. **Category H — Live UI Refresh**: `MemoryManagementDialog` did not auto-refresh on `controller.memory_updated` when already open.

---

## 6. Files Changed

| File | Purpose |
| --- | --- |
| `core/memory_diagnostics.py` | New privacy-safe structured diagnostic tracer (`emit_memory_trace_event`, metadata-only JSONL + logger). |
| `continual_learning/memory/memory_extractor.py` | Expanded natural Indonesian/English explicit save patterns, back-reference multi-turn recovery (`_STORY_BACKREF_RE`, `< 12` words, up to 3 prior user turns), substantive first-person narrative detector, and third-person perspective normalizer (`_normalize_episode_summary_perspective`). |
| `core/inference.py` | Strengthened longitudinal accuracy/perspective grounding rules and wired privacy-safe `save` & `retrieve` forensic trace events. |
| `desktop/main.py` | Connected `controller.memory_updated` to live-refresh an open `MemoryManagementDialog`. |
| `tests/test_episodic_memory_reliability.py` | Added 5 additional natural Indonesian explicit-save phrase tests. |
| `scripts/test_desktop_e2e_forensic.py` | Real 2-process PySide6 desktop GUI Session A → restart → Session B forensic test harness. |

---

## 7. Evidence of the Fix (Real 2-Process Desktop GUI Test)

Executed via `scripts/test_desktop_e2e_forensic.py` (`data/evaluations/m533_desktop_e2e_forensic_results.json`):
- **Process 1 (Session A, `PID 29972`)**:
  - Turn 1: `"Aku akhir-akhir ini sering ragu sama kemampuan diriku sendiri saat menghadapi proyek besar."`
  - Turn 2: `"Nah itu tadi yang bikin aku kepikiran terus, tolong simpan ya biar nanti kita bisa lanjut bahas lagi."`
  - Verified in real `MemoryManagementDialog`: `ui_episode_topic = "personal_self_doubt"`, `ui_episode_linked_thread = "Keraguan terhadap diri sendiri"`, `ui_episode_persistence_status = "committed"`, `ui_episode_summary = "Pengguna akhir-akhir ini sering ragu sama kemampuan dirinya sendiri saat menghadapi proyek besar..."`.
  - Process 1 shut down completely.
- **Process 2 (Session B, `PID 18148`, `initial_history_len = 0`)**:
  - Turn 1 (`"Aku mau lanjut cerita yang kemarin."`, `1,138.65 ms`): *"Tentu saja, aku siap mendengarnya. Cerita tentang keraguanmu terhadap diri sendiri memang sering bikin kita kepikir terus, jadi mari kita lanjutin dari situ. Apa yang baru terjadi atau apa yang sedang kamu rasakan sekarang?"*
  - Turn 2 (`"Ingat nggak soal keraguanku?"`, `963.14 ms`): *"Ya, aku tahu banget soal keraguanmu itu. Kamu sering merasa ragu sama kemampuan diri sendiri saat menghadapi proyek besar, dan itu bikin kepikiran terus. Nah, sekarang apa yang baru terjadi atau apa yang sedang kamu rasakan?"*
  - **Accuracy check**: Exact facts preserved, **zero** fabricated timeline, **zero** `"kemampuan diriku"` perspective confusion, **zero** premature resolution claim.
- **Scorecard**: **9/9 PASS** (`distinct_os_processes`, `db_paths_identical`, `session_a_ui_shows_committed_episode`, `session_a_ui_shows_linked_thread`, `session_a_perspective_normalized`, `session_b_retrieved_episode_injected`, `session_b_recalled_story_accurately`, `session_b_no_perspective_confusion`, `rust_backend_active`).

---

## 8. Full Regression Test Results

- `.\.venv\Scripts\python.exe -m pytest -q`: **159 passed, 0 failed** (all M1–M5.3.3 unit, integration, Rust backend, startup, ACI, and cross-session tests).
- Native Rust PyO3 backend: `configured_mode: "auto"`, `active_backend: "rust"`, `self_check_passed: true`.
- Production `data/cassandra.db`: untouched, `PRAGMA integrity_check = ok`.

---

## 9. Remaining Limitations

1. **Duplicate automatic + explicit episode in the same multi-turn session**: When Turn 1 automatically saves a `personal_self_doubt` episode and Turn 2 explicitly saves the combined Turn 1 + Turn 2 summary, SQLite currently keeps both episodes linked to the same thread (`ui_episodes_count = 2`, `ui_threads_count = 1`). Merging an explicit Turn 2 save into the matching Turn 1 episode from the same session is a clean future refinement.
2. **Natural language edge phrasing**: Rule-based save detection now covers a wide set of Indonesian & English variations, but highly indirect hints without any save/remember/continue cue rely on the substantive narrative detector (`>= 14 words` with first-person reflection cues).
