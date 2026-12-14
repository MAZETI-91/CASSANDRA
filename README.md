# CASSANDRA

**Caring Assistant for Self-awareness, Support, Adaptation, Nurturing, Daily Reflection, and Autonomy**

> *"Your Personal AI Wellness Companion."*

CASSANDRA is a local-first Windows desktop companion for daily journaling, self-reflection, and emotional well-being, powered locally by **Qwen3.5-4B (`Q4_K_M` GGUF via `llama.cpp` CUDA)** with automatic personal memory, adaptive greetings, explicit feedback collection, and metadata-only model monitoring.

> **Non-Clinical Boundary:** CASSANDRA is a personal wellness and self-reflection companion. It does not diagnose, treat, or replace licensed mental health professionals.

---

## Project Structure

```text
CASSANDRA/
├── desktop/
│   ├── main.py                        # Entry point, system tray, native Python worker thread & controllers
│   ├── speaker_sessions.py            # Binds every message to the person who wrote it
│   ├── ui/
│   │   ├── floating_widget.py         # Frameless draggable floating bubble / panel
│   │   ├── chat_panel.py              # Indonesian dark-mode chat panel + explicit per-turn feedback controls
│   │   ├── feedback_dialog.py         # Correction dialog, preference manager, and privacy export review dialog
│   │   ├── memory_dialog.py           # Personal memory manager, pause/resume auto-memory & local export
│   │   ├── people_dialog.py           # Owner-only list of known people, their permissions & ownership review
│   │   ├── speaker_badge.py           # Initials of the person who is talking
│   │   └── monitoring_dialog.py       # Local metadata-only monitoring dashboard & runtime status
│   └── assets/
├── core/
│   ├── backends/
│   │   ├── base_backend.py            # Common InferenceBackend protocol & request/response types
│   │   ├── llama_cpp_backend.py       # Local OpenAI-compatible HTTP backend for llama-server (RTX 3050 CUDA)
│   │   └── transformers_backend.py    # Backend adapter retained for pluggable architecture compatibility
│   ├── llama_server_manager.py        # Managed 127.0.0.1 llama-server.exe lifecycle, health checks & GPU logs
│   ├── gguf_inspector.py              # Binary GGUF header parser (architecture, block count, SHA-256)
│   ├── tool_orchestrator.py           # Policy-gated, bounded local tool execution (<= 3 rounds, no parallel calls)
│   ├── model_registry.py              # SQLite model registry, SHA-256 verification, adapter compatibility guards
│   ├── model_monitor.py               # Metadata-only inference logging, time-filtered metrics & local exports
│   ├── adaptive_greeting.py           # Memory-aware adaptive Indonesian opening greeting with cooldown
│   ├── identity.py                    # Active-speaker prompt block, privacy answers & reply addressee check
│   ├── speaker_identity.py            # Who is typing: claims, natural questions, corrections & consent
│   ├── relationships.py               # Reads who somebody is to the owner, from either side
│   ├── social_recall.py               # What a visit leaves in the log & how the owner hears of it
│   ├── identity_signals.py            # Identity evidence & fusion; interfaces for future voice, camera & screen
│   ├── attribution.py                 # Who said it, whom it is about, fact or opinion, firsthand or hearsay
│   ├── social_profile.py              # Each person's preferred length, style, language & topics
│   ├── prompt_manager.py              # Indonesian system prompt, Qwen3.5 non-thinking template, 2048-tok bound
│   ├── safety.py                      # Non-clinical boundaries, post-output checks, conservative crisis response
│   └── inference.py                   # Thread-safe local generation with request_id, memory & monitoring
├── continual_learning/
│   ├── user_profiles.py               # Memory spaces, speaker permissions, visits & v8 to v10 migrations
│   ├── person_registry.py             # People CASSANDRA knows, whether they talked to it or were only mentioned
│   ├── social_memory.py               # Claimed, confirmed, corrected & past relationships with their source
│   ├── experience_store.py            # Local SQLite store (data/cassandra.db) with migrations & transactions
│   ├── feedback_collector.py          # Explicit opt-in feedback, correction, preference & approval policy
│   ├── dataset_builder.py             # Kaggle-compatible UTF-8 JSONL builder, sensitive flags, SHA-256 & manifest
│   └── memory/                        # Automatic personal memory extractor, manager, retriever, ranker & resolver
├── docs/
│   ├── M4_MODEL_MONITORING.md         # Monitoring schema, dashboard guide, export & privacy boundaries
│   ├── QWEN35_INTEGRATION_REPORT.md   # Initial Qwen3.5-2B architecture & runtime integration report
│   ├── QWEN35_MIGRATION_AND_CLEANUP_REPORT.md # Historical migration to Qwen3.5-2B & legacy cleanup report
│   ├── M5_4_LOCAL_MODEL_EVALUATION_REPORT.md  # M5.4 blinded human & hardware comparison (2B vs 4B)
│   ├── M5_4_1_QWEN35_4B_PRODUCTION_MIGRATION.md # Production promotion of Qwen3.5-4B & 2B asset removal
│   ├── M5_5_MULTI_USER_IDENTITY_REPORT.md # Historical: multi-user profiles & memory isolation
│   ├── M5_6_IMPLEMENTATION_PLAN.md    # Audit, design & risks of the person recognition milestone
│   ├── M5_6_SOCIAL_INTELLIGENCE_REPORT.md # One owner, recognised speakers, attribution & personal style
│   ├── M5_6_2_SOCIAL_MEMORY_REPORT.md # Visits, claimed & confirmed relationships, what the owner hears
│   └── M5_6_2_FOLLOWUP_PERSON_ATTRIBUTES_REPORT.md # Names, nicknames & facts about people, kept for good
├── data/                              # Local private user data (gitignored; never auto-uploaded)
│   ├── journal/
│   ├── feedback/                      # Local reviewed JSONL exports under data/feedback/exports/
│   └── evaluations/                   # Preserved synthetic baseline dataset & historical experiment reports
├── kaggle/                            # Preserved Kaggle benchmark/training notebooks (archive & Qwen3.5 prep)
├── models/
│   └── gguf/qwen35-4b/                # Local verified Qwen3.5-4B-Q4_K_M.gguf (gitignored)
├── tools/
│   └── llama.cpp/                     # Local EV-signed llama-server.exe + CUDA 12 DLLs (gitignored)
├── scripts/
│   ├── verify_qwen35_live.py          # Live RTX 3050 + PySide6 10-turn & tool-calling verification harness
│   └── verify_m56_social_identity_desktop.py # Drives the real app through owner, visitor, unknown person, crash & recovery
├── tests/                             # Automated pytest suite
├── configs/
│   └── app_config.json                # Active Qwen3.5-4B llama.cpp config, memory, monitoring & paths
├── requirements.txt
└── README.md
```

---

## Current Runtime & Milestones

### Primary Model — Qwen3.5-4B Q4_K_M (`llama.cpp` CUDA)
- **Sole Primary Model:** `qwen35-4b-q4-k-m` (`Qwen/Qwen3.5-4B`, `Q4_K_M` GGUF, `2,891.63 MiB`, `4096` default context window, non-thinking mode by default) served exclusively over loopback `127.0.0.1:12345` by EV-signed `llama-server.exe` (`CUDA 12`, full `33/33` GPU layer offload on NVIDIA RTX 3050 6 GB Laptop GPU).
- Legacy `Qwen3-0.6B` and superseded `Qwen3.5-2B` weights have been removed from runtime and registry while preserving all personal data (`data/cassandra.db`) and historical research/experiment archives (`kaggle/`, `data/evaluations/`, `docs/`). See [docs/M5_4_1_QWEN35_4B_PRODUCTION_MIGRATION.md](docs/M5_4_1_QWEN35_4B_PRODUCTION_MIGRATION.md).

### Core Capabilities
- **Floating Desktop App (M1 + M4.1):** Frameless, draggable, always-on-top PySide6 dark-mode floating window with compact bubble / expanded panel modes, system tray integration, and a native Python `threading.Thread` + FIFO `queue.Queue` worker for crash-free multi-turn inference.
- **Automatic Personal Memory & Adaptive Greeting (M4.2 / M4.2.1):** Local SQLite personal memory extraction, policy validation, deterministic identity recall (`PersonalFactResolver`), LLM-grounded memory retrieval, and adaptive Indonesian greetings.
- **One Owner, Recognised People (M5.6):** The app opens straight into its owner's session. When somebody else says who they are ("aku Cici"), CASSANDRA talks to them as themselves, with a conversation and, once they agree to be remembered, memories of their own; when it is unsure it asks in plain words. Private memories never cross between people. People are recognised from typed text only, which is a signal and not proof: recognition alone never opens the owner's encrypted data or administration. Voice, camera, and screen recognition are interfaces without an implementation. See [docs/M5_6_SOCIAL_INTELLIGENCE_REPORT.md](docs/M5_6_SOCIAL_INTELLIGENCE_REPORT.md).
- **Remembering Visitors (M5.6.2):** When the owner asks "Tadi kamu ngobrol sama siapa?", the app answers from its visit log, not from the model: who introduced themselves, when, general topics, and a reminder that a typed name is the only evidence. What somebody says they are to the owner stays a claim until the owner confirms or corrects it, and earlier states are kept as history. What a visitor told is stored only after they agree; otherwise the log keeps name, time, and general topics for 90 days. The owner can review and delete all of it. See [docs/M5_6_2_SOCIAL_MEMORY_REPORT.md](docs/M5_6_2_SOCIAL_MEMORY_REPORT.md).
- **Who People Are and What They Are Called (M5.6.2):** One message or several can introduce somebody: full name, the name others use, the owner's own nickname, and the relationship all go to one profile, each with its source, before the reply is written. The model is told what was just said and questions about it are taken out of the reply. Facts ("suka kopi susu") are kept apart from stories, so an introduction never counts as one. See [docs/M5_6_2_FOLLOWUP_PERSON_ATTRIBUTES_REPORT.md](docs/M5_6_2_FOLLOWUP_PERSON_ATTRIBUTES_REPORT.md).
- **Personal Conversation Style (M5.6):** Each person's stated wishes ("jawabanmu kepanjangan", "ngobrol pakai gue-lo", "kalau bahas kode, jelasin detail") shape the length, tone, and language of their own replies. The current message always wins over stored wishes, and nothing is assumed from a name or relationship.
- **Explicit Feedback & Privacy-Reviewed Export (M3):** Per-message controls (`Membantu`, `Kurang membantu`, `Koreksi`, `Simpan contoh belajar`) stored locally in `data/cassandra.db` with opt-in JSONL export and conservative PII warnings.
- **Privacy-First Model Monitoring (M4):** Metadata-only telemetry (`request_id`, `model_id`, `runtime_backend`, `runtime_version`, `model_sha256`, `latency_ms`, `tokens/sec`, `VRAM`, `RAM`) with zero raw prompt/response/journal logging.

> **Local Storage Security Note:** `data/cassandra.db` is a standard local SQLite database and is **not encrypted at rest by default**. Protect your Windows user account with a strong password/PIN and enable disk encryption (such as BitLocker).

---

## Local Setup (Drive `D:` Convention)

Follows `D:\Experiment Area\STRUKTUR_DIREKTORI.txt` so virtual environments, pip caches, models, and runtime tools stay on drive `D:`:

```powershell
cd "D:\Experiment Area\Project\CASSANDRA"
& "D:\Experiment Area\sdks\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\pip.exe install --cache-dir "D:\Experiment Area\cache\pip" -r requirements.txt
```

## Running CASSANDRA

```powershell
cd "D:\Experiment Area\Project\CASSANDRA"
.\.venv\Scripts\python.exe -m desktop.main
```

Optional flags:
- `--start-compact` — launch directly in compact floating bubble mode
- `--no-tray` — launch without system tray icon
- `--db-path "<path>"` — use a custom SQLite database path (for isolated testing)
- `--smoke-prompt "<pesan>"` — run a single synthetic end-to-end live GUI inference smoke test as an unknown speaker (no memory is read or stored) and exit cleanly
- `--auto-close-ms 1500` — launch and exit automatically after 1.5s
- `--verbose` — enable debug logs

## Running Tests

```powershell
cd "D:\Experiment Area\Project\CASSANDRA"
.\.venv\Scripts\python.exe -m pytest -v
```
