# CASSANDRA M5.2 — Startup Experience & Longitudinal Personal Memory Engineering Report

**Project:** CASSANDRA (Local Personal AI Wellness Companion)  
**Branch:** `feature/qwen35-runtime`  
**Primary Model & Runtime:** `Qwen3.5-2B Q4_K_M` via `llama.cpp` CUDA (`llama-server.exe`, 127.0.0.1 loopback only)  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM), 12 GB System RAM, Windows 11  
**Date:** 2026-12-07

---

## 1. Executive Summary

Milestone M5.2 resolves two core user-experience bottlenecks in CASSANDRA while keeping `Qwen3.5-2B Q4_K_M` on `llama.cpp` CUDA as the single primary local model (zero extra models, zero cloud dependencies, zero weakening of Windows Smart App Control):

1. **Startup Experience & Model Preloading (Part A):** Replaced lazy first-message initialization with an animated dark-mode startup screen (`desktop/ui/startup_screen.py`) backed by an 8-stage non-blocking startup pipeline (`core/startup_manager.py`) on a native Python `threading.Thread`. First-message wall-clock latency dropped from **4,862.2 ms → 654.1 ms** (**-86.5% / -4.21 s faster**) in the isolated benchmark, and reached **472.6 ms** in the live PySide6 desktop GUI smoke test.
2. **Longitudinal Personal Memory (Part B):** Upgraded local SQLite (`data/cassandra.db`) non-destructively from memory schema v1 to v2 (with automatic `PRAGMA integrity_check`-verified backup prior to migration), adding structured identity separation (`full_name` vs `preferred_name`), people & evolving relationships (`memory_people`), episodic stories (`memory_episodes` + `memory_episode_people`), cross-session ongoing threads (`memory_threads`), FTS5 search (`memory_longitudinal_fts`), fail-closed Windows DPAPI-encrypted sensitive storage (`memory_sensitive_records`), outbound RAG sanitization, and a 6-category Memory Management UI (`desktop/ui/memory_dialog.py`).

All **122 automated tests** pass (`111` existing M1–M5.1 regression tests + `11` comprehensive M5.2 test suites covering all 26 memory scenarios and all 14 startup requirements), and live RTX 3050 verification passed **4/4 dynamic greeting checks**, **9/9 multi-session longitudinal checks**, and **full live PySide6 GUI startup + smoke inference**.

---

## 2. Startup Preloading Architecture

`core/startup_manager.py` orchestrates an explicit 8-stage sequential pipeline before transitioning the user into interactive chat:

| Stage # | Stage Code | Indonesian Status Message | Key Work Performed |
|---:|---|---|---|
| 1 | `APP_INIT` | *Menyiapkan ruang percakapan...* | Ensures local config and SQLite directory readiness. |
| 2 | `MODEL_VALIDATION` | *Memeriksa model AI lokal...* | Verifies `llama-server.exe` binary, GGUF path/architecture/SHA-256 identity, and CUDA GPU availability (`nvidia-smi`). |
| 3 | `START_RUNTIME` | *Membangunkan kecerdasan CASSANDRA...* | Stops any stale unhealthy server (zero duplicates on retry) and launches `LlamaCppBackend.load()` bound strictly to `127.0.0.1`. |
| 4 | `HEALTH_CHECK` | *Memastikan mesin AI siap merespons...* | Confirms `GET /health` + `GET /v1/models`, checks CUDA GPU offload logs (`26/26` layers), classifies server startup vs model loading errors. |
| 5 | `MODEL_WARMUP` | *Melakukan pemanasan awal model...* | Executes **exactly one** minimal silent internal inference (`max_new_tokens=8`, `temperature=0.0`, `enable_thinking=False`). |
| 6 | `MEMORY_INIT` | *Menyiapkan ingatan personal...* | Verifies SQLite `PRAGMA integrity_check`, sweeps expired temporary memories, retires stale ongoing threads (>21 days → `historical`), loads only lightweight greeting context. |
| 7 | `GENERATE_GREETING` | *Menyusun sapaan untukmu...* | Generates **one** dynamic, privacy-filtered opening greeting via Qwen3.5-2B (with deterministic safe fallback). |
| 8 | `APP_READY` | *CASSANDRA siap menemanimu.* | Unlocks chat composer/send controls, stops startup animation, and transitions `FloatingWidget` to `ChatPanel`. |

**Thread Safety & Lifecycle Guarantees:**
- Executes strictly on a native CPython `threading.Thread` (`CassandraStartupThread-N`) — NEVER Qt `QThread`, preserving our Python 3.13 + PySide6 + CUDA stability fix.
- Communicates exclusively via `Qt.ConnectionType.QueuedConnection` signals (`stage_changed`, `startup_succeeded`, `startup_failed`).
- On failure, `StartupManager` immediately stops any partially started `llama-server`, surfaces a user-friendly message + error category + sanitized technical diagnostics (RAM/VRAM + last 12 lines of `llama-server` log, zero private data), and offers **Coba Lagi (Retry)**, **Lihat Diagnostik**, and **Tutup**.
- On early application close during startup, `cancel_and_cleanup()` sets `cancel_event`, joins the thread cleanly, and stops any partial `llama-server` — leaving zero orphan processes.

---

## 3. Animated Startup Screen Design & UX Responsiveness

`desktop/ui/startup_screen.py` integrates into `FloatingWidget`'s expanded body via an inner `QStackedWidget` (`self._expanded_body_stack`), preserving standalone `FloatingWidget()` compatibility for existing tests while launching directly into `StartupScreen` from `desktop/main.py`:

- **Visual Identity:** Deep slate `#0B1120` / `#0F172A` surface with sky-blue `#38BDF8` & soft indigo ambient lighting matching `FloatingWidget`.
- **Smooth `QPainter` Animation:** Breathing radial glow, dual counter-rotating orbital arcs, 3 subtle drifting light particles, and stylized `"C"` emblem driven by a lightweight 45 ms `QTimer` (~22 fps).
- **Honest Progress Indication:** Uses a custom `_IndeterminateShimmerBar` plus real stage count (`Tahap X dari 8`) and real status messages — **never fabricates fake percentages** (no `80%` or `90%` guesses).
- **Input Gating:** `ChatPanel.set_startup_ready(False)` disables composer input, send button, and programmatic `submit_text()` until `APP_READY` fires.
- **CPU Hygiene:** The animation `QTimer` stops automatically on `set_ready()`, `set_error()`, and `hideEvent()`.

---

## 4. Model Preloading, Real Health Checks & Single Silent Warm-Up

- **Single Owned Process:** `LlamaServerManager` binds strictly to `127.0.0.1:12345`, never kills unrelated external processes, and reuses the already-healthy server without reloading on first chat turn.
- **Silent Warm-Up Invariants:** Executed at most once per startup (`warmup_count == 1`), strictly isolated from `ChatPanel._history`, `MemoryExtractor`, and `ChatPanel` message bubbles. Verified both in automated tests (`test_startup_preloader.py`) and live evaluation (`warmup=201.6 ms` headless / `184.5 ms` live GUI).

---

## 5. Actual Measured Startup Duration & First-Message Latency (RTX 3050 6 GB)

Measured on live hardware (`scripts/evaluate_m52_live.py` and `python -m desktop.main --no-tray --smoke-prompt ...`) using `Qwen3.5-2B Q4_K_M`:

### First-Message Latency: BEFORE vs AFTER Preloading

| Metric | BEFORE (M5.1 Lazy Cold-Start) | AFTER (M5.2 Preloaded + Warm-Up) | Delta / Improvement |
|---|---:|---:|---|
| **First-Message Wall-Clock Latency (Benchmark)** | `4,862.2 ms` | **`654.1 ms`** | **-4,208.1 ms (-86.5%)** |
| **First-Message Wall-Clock Latency (Live PySide6 GUI)** | ~4,800–5,000 ms | **`472.6 ms`** | **~90% faster interaction** |
| Generation Speed (`tokens/sec`) | `90.36 tok/s` | `89.09 tok/s` (GUI) | Steady full GPU speed |
| GPU Layer Offload | `26 / 26` layers | `26 / 26` layers | 100% CUDA offloaded |
| Peak GPU VRAM Usage | ~1,431 MiB / 6,144 MiB | `1,431–1,435 MiB / 6,144 MiB` | Low, ~23% of 6 GB VRAM |
| System RAM Available | ~1,340 MiB | `1,341.7 MiB` | Stable, zero leak |

### Real 8-Stage Startup Breakdown (Cold Start on RTX 3050)

| Stage | Measured Duration (ms) | Share of Total |
|---|---:|---:|
| 1. `APP_INIT` | `7.66 ms` | 0.2% |
| 2. `MODEL_VALIDATION` | `86.65 ms` | 1.9% |
| 3. `START_RUNTIME` (spawn `llama-server` + CUDA weight load) | `3,871.10 ms` | 83.0% |
| 4. `HEALTH_CHECK` (`/health` + `/v1/models`) | `30.35 ms` | 0.7% |
| 5. `MODEL_WARMUP` (1 minimal silent inference) | `201.62 ms` | 4.3% |
| 6. `MEMORY_INIT` (integrity check + expiry/retirement + light load) | `13.95 ms` | 0.3% |
| 7. `GENERATE_GREETING` (dynamic Qwen3.5-2B greeting) | `454.08 ms` | 9.7% |
| 8. `APP_READY` | `0.04 ms` | < 0.1% |
| **Total Preload Startup Duration (Benchmark / Live GUI)** | **`4,665.5 ms` / `4,856.4 ms`** | **100%** |

---

## 6. Dynamic Session-Opening Greeting Engine & Privacy Guards

`core/adaptive_greeting.py` adds `generate_dynamic_llm_greeting(...)` (`GreetingMode.DYNAMIC_LLM`) alongside the deterministic fallback:

- **Inputs Used:** Local time of day (`pagi`/`siang`/`sore`/`malam`), `preferred_name` ONLY (never `full_name`), `pronoun_style`, up to 1 greeting-safe ongoing thread or safe project/goal/commitment, and `last_greeting_text` for anti-repetition.
- **Hard Output Guards:** Automatically rejects and falls back to deterministic safe phrasing if LLM output contains `full_name` (when distinct from `preferred_name`), any sensitive topic keyword (`mantan`, `putus`, `bertengkar`, `konflik`, `alamat rumah`, `jl.`), any decrypted `memory_sensitive_records` value, fabricated prior history on a new user, fake human experience claims, >1 question mark, or exact repetition of the prior session's greeting.
- **Session Cap:** Enforced via `_greeted_sessions` so at most one opening greeting is ever produced per session.

---

## 7. SQLite v2 Schema Design & Verified Non-Destructive Migration

`continual_learning/memory/memory_manager.py` bumps `CURRENT_MEMORY_SCHEMA_VERSION` from `1` → `2` using strictly additive DDL inside a single transaction:

- **Automatic Verified Backup:** Before migrating any pre-existing non-empty database (`_needs_upgrade_backup()`), `create_verified_db_backup()` copies the database via SQLite's online Backup API (`src_conn.backup(dst_conn)`) into `data/backups/` (gitignored) and validates `PRAGMA integrity_check == 'ok'` on the backup before touching the live DB.
- **New v2 Tables:**
  - `memory_people` — canonical name, `aliases_json`, `relationship_to_user`, `relationship_status`, `relationship_history_json`, `relevant_context_json`, `disambiguator`, timestamps, `status` (`active`/`archived`/`merged`/`deleted`), `merged_into_person_id`.
  - `memory_episodes` + `memory_episode_people` — `occurred_date`, `topic`, `summary`, episode-scoped `user_stated_feelings`, `user_intent`, `unresolved_context`, `importance`, `status` (`active`/`resolved`/`archived`/`deleted`), many-to-many links to `memory_people`.
  - `memory_threads` — `topic`, `title`, `people_ids_json`, `last_known_context`, `already_explained_json`, `status` (`ongoing`/`resolved`/`historical`/`archived`/`deleted`), `user_preference_mode`, `sensitive_for_greeting`.
  - `memory_sensitive_records` — `record_type`, `label`, `encrypted_value` (DPAPI ciphertext), `encryption_scheme`, `explicit_user_request`, `status`.
  - `memory_longitudinal_fts` — SQLite FTS5 virtual table (`unicode61 remove_diacritics 2`) indexing active people, episodes, and threads with graceful `LIKE` fallback.
- **Zero Data Loss Verified:** All existing `memory_items`, `memory_history`, `memory_settings`, `feedback_records`, `inference_logs`, `model_registry`, and `model_switch_events` remain intact (`test_scenario_26_...` + read-only check on real `data/cassandra.db`).

---

## 8. Structured Profile Identity, Pronoun Adaptation & People/Relationship Memory

Implemented across `continual_learning/memory/longitudinal_memory.py`, `memory_extractor.py`, `memory_retriever.py`, `personal_fact_resolver.py`, and `core/conversation_depth.py`:

- **Full Name vs Preferred Name:** `"Nama lengkapku Bagus Pratama Putra, tapi panggil aku Bagus aja"` saves `profile.full_name` separately from `profile.preferred_name`. Greetings and general turns use `preferred_name` exclusively; `profile.full_name` is excluded from default prompt injection and returned only when explicitly requested (`PersonalFactIntent.FULL_NAME_LOOKUP`).
- **Adaptive Pronouns/Register:** Supports `aku-kamu`, `gue-lo`, `saya-Anda`, `name_based`, `neutral`, and `auto_mirror` (gently mirrors user's tone without locking permanently from a single turn).
- **People, Aliases, Transitions & Disambiguation:**
  - Resolves canonical names, nicknames/aliases (`"Din"` → `Dina`), relationship labels (`"pacarku"`, `"mantanku"`), and cross-session pronouns (`"dia"`).
  - Handles relationship evolution cleanly (`partner` → `ex_partner` appends to `relationship_history_json` without creating contradictory duplicates).
  - Keeps same-name people strictly separated via `disambiguator` and role compatibility checks (`Rina` classmate vs `Rina` colleague).
  - Detects ambiguous entity/pronoun references deterministically and asks a concise clarification question (`"Biar aku nggak salah tangkap, maksudmu Rina (Rekan Kerja) atau Rina (Teman Kampus / Kuliah)?"`) instead of guessing.
  - Supports clean duplicate merging (`merge_people`) re-linking all episodes and threads safely.

---

## 9. Episodic Memory, Ongoing Threads & Lifecycle Management

- **Episode-Scoped Feelings:** Explicit user-stated feelings (`"kecewa"`, `"kesal"`, `"lega"`) are stored strictly on the episode row (`memory_episodes.user_stated_feelings`) — NEVER promoted into permanent personality or psychological traits in `profile`.
- **No Repeated Questions:** `memory_threads.already_explained_json` records key facts already shared by the user and injects them concisely during retrieval so CASSANDRA continues naturally.
- **Corrections & Resolution:** Explicit story corrections (`"Bukan soal liburan, sebenarnya soal rencana kerja"`) update the active episode/thread in place; resolution cues (`"Masalah sama Dina sudah selesai, kami sudah baikan"`) transition the thread and linked active episodes to `resolved`.
- **Stale Thread Retirement:** `retire_stale_threads(max_age_days=21)` moves inactive ongoing threads to searchable `historical` status during Stage 6 (`MEMORY_INIT`).

---

## 10. Sensitive Memory Protection (Windows DPAPI) & External RAG Isolation

- **OS-Backed Encryption (`continual_learning/memory/sensitive_crypto.py`):** Uses Windows `crypt32.dll` `CryptProtectData` / `CryptUnprotectData` (`CRYPTPROTECT_UI_FORBIDDEN`, `windows_dpapi_v1`) bound to the current Windows user profile — zero external dependencies and zero plaintext key files.
- **Fail-Closed Design:** If OS DPAPI encryption is unavailable, `LocalSensitiveVault` raises `SensitiveCryptoUnavailableError` and refuses to store sensitive data in plaintext.
- **Explicit-Request-Only Gate:** Street addresses mentioned casually (*"Tadi paketku salah kirim ke Jl. Kenanga No. 8, Solo"*) are blocked from both `memory_sensitive_records` and plaintext `profile.location`. Storage occurs ONLY when an explicit remember/save request is stated.
- **Hard Secret Prohibitions:** Passwords, API keys, PINs, OTPs, bank accounts, NIK/KTP, clinical diagnoses, and trauma disclosures remain hard-blocked by `MemoryPolicy` even when explicitly requested. Third-party phone numbers and street addresses are scrubbed from person context notes.
- **Strict Injection & Export Isolation:** Encrypted addresses are NEVER included in greetings, NEVER injected into unrelated turns, and NEVER written in plaintext to local JSON exports.
- **External RAG Protection (`rag/query_sanitizer.py`):** Added street-address regex stripping plus `QuerySanitizer.collect_private_memory_values(memory_manager)`, guaranteeing profile names, people names/aliases, and DPAPI-protected addresses are stripped locally before any external query leaves the device.

---

## 11. Six-Category Personal Memory Management UI

`desktop/ui/memory_dialog.py` upgrades the dark-mode dialog into a 6-tab `QTabWidget` while preserving 100% of existing M4.2 attributes, controls, and tests:

1. **1. Profil Saya:** Structured profile/project/goal/routine table, identity header summary, keyword search, category & status filters, provenance/audit-history inspector, edit, archive/restore, delete.
2. **2. Orang yang Kusebut:** Active people table with aliases, relationship role, status, disambiguator, relationship-history inspector, **Edit Hubungan / Info**, **Gabungkan Duplikat (Merge)**, archive, delete.
3. **3. Cerita Penting:** Episodic memories table with date, topic, summary, linked people, status, importance, episode-feeling inspector, edit summary, **Tandai Selesai**, archive, delete.
4. **4. Topik Berjalan:** Ongoing/resolved/historical threads with greeting-safety column, `already_explained` inspector, **Tandai Selesai**, archive, delete.
5. **5. Preferensi Pribadi:** Inline quick editor for preferred addressing name and pronoun/register style (`auto_mirror`, `aku-kamu`, `gue-lo`, `saya-Anda`, `name_based`, `neutral`) plus full preferences table.
6. **6. Informasi Sensitif:** DPAPI-protected records masked by default (`[Terenkripsi lokal • windows_dpapi_v1]`), on-demand **Tampilkan / Sembunyikan Nilai**, edit (re-encrypts), delete single record, and **Hapus Semua Info Sensitif** separately from normal memories.

Global controls remain prominently accessible: **Jeda/Lanjutkan Memori Otomatis**, adaptive greeting toggle, temporary-expiry days, **Ekspor Lokal (JSON)** (sensitive values strictly excluded/masked), and **Hapus Semua Memori**.

---

## 12. Automated Regression & Live Verification Summary

| Suite / Verification | Scope | Result |
|---|---|---|
| `tests/test_longitudinal_memory.py` | All 26 M5.2 memory scenarios + v1→v2 backup/migration + DPAPI + RAG guard + 6-tab UI | **7 / 7 test groups PASSED** |
| `tests/test_startup_preloader.py` | All 14 M5.2 startup requirements (animation, GUI ticks, native thread, 8 stages, single warm-up, input gating, retry, cancel/no-orphan, greeting guards) | **4 / 4 test groups PASSED** |
| Existing M1–M5.1 test suites | FloatingWidget, PromptManager, SafetyGuard, Feedback GUI, Model Monitoring, Personal Memory, Personal Fact Resolver, Hybrid RAG, Qwen3.5 Runtime, Adaptive Conversation | **111 / 111 PASSED** |
| **Total Automated `pytest` Suite** | Full repository regression | **`122 passed in 19.37s`** |
| `scripts/evaluate_m52_live.py` | Live RTX 3050 BEFORE/AFTER latency + 4 live dynamic greetings + 3-session longitudinal recall | **ALL CHECKS PASSED (`4/4` greetings, `9/9` longitudinal)** |
| Live PySide6 GUI Smoke (`desktop.main`) | Animated startup screen → preload (`4,856.4 ms`, `26/26` GPU layers) → dynamic greeting → first reply (`472.6 ms`) → clean exit (`pid` stopped) | **EXIT CODE 0 (Zero orphans)** |
| Real `data/cassandra.db` Integrity | Read-only verification | **`PRAGMA integrity_check = ok` (Untouched, 0 data loss)** |

---

## 13. Known Limitations & Honest Future Hardening Directions

1. **Cold-Start Disk/CUDA Floor (~3.9 s):** `START_RUNTIME` (`3,871 ms`, 83% of startup) is bounded by loading the ~1.2 GB `Qwen3.5-2B Q4_K_M` GGUF weights from disk into RTX 3050 VRAM. The animated startup screen makes this transparent and responsive, and first-message interaction after readiness is sub-second (`473–654 ms`).
2. **Rule-Structured Longitudinal Extraction Scope:** Longitudinal extraction runs deterministically in <5 ms with zero extra VRAM/LLM calls to avoid 2B hallucination risks. Unconventional slang phrasings for people or complex multi-clause stories without explicit relationship/story cues may not auto-extract and can instead be refined via the 6-category Memory UI or future sequential local LLM structured extraction.
3. **Small-Model (2B) Perspective & Register Variance:** In live evaluation, Qwen3.5-2B occasionally mixed `saya`/`aku` on one turn or briefly echoed *"kita"* instead of *"kamu dan Dina"* when referencing a first-person episode summary. Normalizing stored episode summaries into concise third-person user-owned framing (`"Pengguna dan Dina berdebat..."`) is a low-risk next enhancement.
4. **Windows-Specific DPAPI Scope:** `windows_dpapi_v1` relies on Windows `CryptProtectData` tied to the current Windows user account (matching CASSANDRA's Windows 11 target platform). On non-Windows OSes, sensitive storage fails closed by design unless a platform keyring backend is added.
5. **Semantic Vector Search Deferred:** Longitudinal recall currently uses SQLite FTS5 (`unicode61 remove_diacritics 2`) plus entity/relationship/pronoun graph resolution. `MemoryRetrievalBackend` remains cleanly pluggable for optional local embeddings in a future milestone if VRAM/RAM headroom permits.
