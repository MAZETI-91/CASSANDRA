# CASSANDRA M5.3.2 — Cross-Session Episodic Recall Evaluation

- **Date**: 2026-12-10
- **Hardware / Runtime**: NVIDIA RTX 3050 6 GB · Qwen3.5-2B Q4_K_M (`llama.cpp` CUDA) · Python 3.13.17 · Native Rust PyO3 (`active_backend: "rust"`)
- **Test Isolation**: 100% synthetic identities (`Bima`, synthetic self-doubt & career-dilemma stories) in isolated `tempfile.TemporaryDirectory()` SQLite databases. Production `data/cassandra.db` was never modified (`PRAGMA integrity_check = ok`).

---

## 1. Automated Cross-Session & Reliability Suite (`tests/test_episodic_memory_reliability.py`)

Executed as part of the full regression suite (`.\.venv\Scripts\python.exe -m pytest -q`):
- **Result**: **`154 passed in 20.24s`** (0 failed, 0 skipped regressions).

| Scenario | Verification | Result |
| --- | --- | --- |
| Explicit save intent variations (7 Indonesian phrases) | `detect_explicit_story_save_intent()` | **PASS (7/7)** |
| Casual utterances excluded from explicit save | `detect_explicit_story_save_intent()` | **PASS** |
| Session A multi-turn explicit save (Turn 1 story + Turn 2 save command) | `episodes_saved == 1`, `threads_updated == 1`, `state_history == [received, extracting, policy_checked, saving, committed]` | **PASS** |
| Retry idempotency | Duplicate re-processing produces `episodes_saved == 0`, total active episodes remains `1` | **PASS** |
| Session B fresh recall (ZERO Session A history) — 3 continuation phrasings | `"Aku mau lanjut cerita yang kemarin."`, `"Ingat nggak soal keraguanku?"`, `"Kita lanjut bahas masalah yang pernah aku ceritain."` all retrieve episode + thread | **PASS (3/3)** |
| Explicit save when passive auto-memory is paused | Honored with `write_state == "committed"` | **PASS** |
| Explicit save containing credentials (password) | Blocked with `write_state == "policy_rejected"`, `reason_code == "prohibited_credentials"`, 0 episodes saved | **PASS** |
| Friend story (`Bima`) → correction → resolution → explicit forget | All 4 lifecycle transitions verified in SQLite | **PASS** |
| Multiple ongoing topics + generic continuation cue | Triggers `ambiguous_entity == True` + clarification hint instead of guessing | **PASS** |
| Empty DB + continuation cue | Injects honesty guard (never fabricates past stories) | **PASS** |
| Memory Monitoring UI (`MemoryManagementDialog` offscreen Qt) | Displays committed episode, linked thread, `committed` persistence status, write-events audit table, and search filter | **PASS** |
| Native Rust backend active | `configured_mode == "auto"`, `active_backend == "rust"`, `self_check_passed == True` | **PASS** |

---

## 2. Live Qwen3.5-2B CUDA Cross-Session Evaluation (`scripts/evaluate_m532_cross_session_live.py`)

Raw artifact: `data/evaluations/m532_cross_session_live_results.json`

### Session A (Isolated DB, Live Qwen3.5-2B)
- **Turn 1 (User)**: `"Aku sebenarnya sering ragu sama kemampuan diriku sendiri akhir-akhir ini."`
  - **CASSANDRA**: `"Kenapa kamu merasa ragu? Ceritakan lebih lanjut tentang apa yang sedang bikin pikiranmu berputar, biar aku dengar dulu sebelum kita bahas."`
- **Turn 2 (User)**: `"Tolong simpan cerita penting ini agar bisa kita lanjutkan di sesi berikutnya."`
  - **Pre-reply SQLite Commit**: `episodes_committed = 1`, `topic = "personal_self_doubt"`, `thread_title = "Keraguan terhadap diri sendiri"`, `latest_write_state = "committed"`, `state_history = ["received", "extracting", "policy_checked", "saving", "committed"]`.
  - **CASSANDRA**: `"Baik, aku sudah menyimpan cerita kamu tentang rasa ragu tadi. Kita akan lanjutkan membicarakan hal itu kapan saja kamu mau berbagi lagi."`

### Session B (Brand-New `MemoryManager` + `MemoryRetriever` + `InferenceEngine`, ZERO Session A History)
- **Turn 1 (User)**: `"Aku mau lanjut cerita yang kemarin."` (`807.62 ms`)
  - **CASSANDRA**: `"Ah, aku paham banget, kamu nggak perlu khawatir lagi sama diri sendiri. Cerita itu penting buat kita ngobrolin santai. Apa ada bagian di situ yang baru saja kamu bahas yang bikin kamu ragu, atau ada hal lain yang pengen kamu ceritain?"`
- **Turn 2 (User)**: `"Ingat nggak soal keraguanku?"` (`725.41 ms`)
  - **CASSANDRA**: `"Iya, aku ingat banget soal keraguanmu itu. Kamu sering merasa ragu sama kemampuan diriku sendiri, bukan cuma sekarang tapi juga sejak lama. Itu memang bikin kamu sering berpikir dua kali sebelum mengambil keputusan atau mencoba hal baru."`

### Live Verification Scorecard

| Check | Result |
| --- | --- |
| `session_a_episode_committed` | **PASS (`true`)** |
| `session_a_thread_created` | **PASS (`true`)** |
| `session_a_write_state_committed` | **PASS (`true`)** |
| `session_b_recalled_without_history` | **PASS (`true`)** |
| `session_b_morphological_recall` (`keraguanku` → `ragu`) | **PASS (`true`)** |
| `rust_backend_active` (`active_backend == "rust"`) | **PASS (`true`)** |

**Overall Live Cross-Session Score**: **6/6 PASS**.
