# CASSANDRA — Tauri 2 Desktop Migration Architecture

**Project:** CASSANDRA  
**Milestone:** Next Phase — Milestone 2 (Desktop Modernization)  
**Branch:** `feature/qwen35-runtime`  
**Target Platform:** Windows 11 (x64, WebView2 Evergreen Runtime)

---

## 1. Architectural Principle

**Migrate the UI presentation and native desktop shell ONLY — do NOT rewrite CASSANDRA's intelligence, memory, RAG, or runtime engines.**

| Layer | Technology | Responsibility |
|---|---|---|
| **Frontend UI** | Tauri 2 + React 19 + TypeScript + Vite + Tailwind CSS | Modern dark/light workspace (`Chat`, `Memory`, `People`, `Knowledge`, `Research`, `Settings`), SSE token streaming, conversation sidebar, model selector, source/context inspector. |
| **Native Desktop Shell** | Rust (`apps/desktop-tauri/src-tauri`) | Window management, native lifecycle, starting/stopping the Python core service, secure loopback IPC client with per-session Bearer auth, narrow Tauri 2 capability policy, guaranteed child-process cleanup on exit, standalone Windows installer/portable packaging. |
| **Existing Core Backend** | Python 3.13 + Rust/PyO3 + SQLite + `llama.cpp` CUDA (`core/local_api_server.py`) | Reuses 100% of `InferenceEngine`, `LlamaCppBackend`, `ModelProfileCatalog` (Gemma Full-VRAM D3 Primary + Qwen3.5-4B Fallback + Gemma Hybrid Vision), `StartupManager`, `MemoryManager`, `PersonRegistry`, `AgenticRagOrchestrator`, `ExaSearchProvider`, `LlamaCppEmbeddingClient`, Rust/PyO3 scoring, `data/cassandra.db`, and `data/rag_index.db`. |
| **Legacy Fallback UI** | PySide6 (`desktop/main.py`) | Preserved 100% functional until Tauri passes full manual owner acceptance testing (UAT). |

---

## 2. Protected Local IPC Security Model

No unauthenticated localhost control endpoints are exposed, and the frontend receives **zero** arbitrary shell execution permissions.

```mermaid
flowchart LR
    UI["React/TS WebView (Tauri 2)\nNarrow Capabilities Only"]
    RUST["Tauri Rust Backend\nSession Token Owner + Lifecycle Guard"]
    CORE["Python Core Service (core/local_api_server.py)\n127.0.0.1:<ephemeral_port>\nBearer Auth Required on Every Route"]
    LLM["llama-server.exe\nGemma 4 E4B Full-VRAM D3\n(or Hybrid Vision / Qwen Fallback)"]
    EMB["llama-server.exe --embeddings\nEmbeddingGemma-300M (CPU-only)"]
    DB[("SQLite\ncassandra.db + rag_index.db")]
    PID["Protected Runtime PID Registry\ndata/runtime_pids.json"]
    MON["CASSANDRA Resource Monitor\n(Standalone Tauri 2 + Rust)"]

    UI <-->|"Typed Tauri Commands & Events"| RUST
    RUST <-->|"HTTP/SSE + X-Cassandra-Token / Bearer"| CORE
    CORE <--> LLM
    CORE <--> EMB
    CORE <--> DB
    CORE -->|"Atomic PID + Event Updates"| PID
    MON -.->|"Read-Only Verified PID Lookup"| PID
```

### Security Invariants
1. **Per-Launch Cryptographic Token:** Rust generates a 256-bit random hex token on startup and passes it to `core/local_api_server.py` strictly via process environment (`CASSANDRA_IPC_TOKEN`) — never as a CLI argument visible in Task Manager!
2. **Loopback-Only Binding:** `core/local_api_server.py` binds exclusively to `127.0.0.1` on an OS-assigned ephemeral port (`port=0`), returning the bound port via stdout handshake (`CASSANDRA_CORE_READY {"port": ..., "pid": ...}`).
3. **Zero Unauthenticated Routes:** Every route (including `/v1/health`, `/v1/chat`, `/v1/runtime/*`, `/v1/memory/*`, `/v1/people/*`, `/v1/knowledge/*`, `/v1/research/*`, `/v1/settings/*`) rejects missing or mismatched `Authorization: Bearer <token>` with `HTTP 401` using constant-time comparison (`hmac.compare_digest`).
4. **Narrow Tauri 2 Capabilities:** `src-tauri/capabilities/default.json` grants ONLY `core:default` and explicit file-picker dialog access for image/document selection — **no `shell:allow-execute`**, no wildcard filesystem writes, no remote URL execution.
5. **Guaranteed Shutdown & Process Cleanup:** On Tauri `RunEvent::ExitRequested` / `Exit`, Rust calls `POST /v1/runtime/shutdown`, waits up to 5 s for `llama-server.exe` and `EmbeddingGemma` to release GPU VRAM (`0 MiB`), and forcefully terminates only CASSANDRA-owned child handles if unresponsive.

---

## 3. Core Local API Surface (`core/local_api_server.py`)

Implemented using Python's stdlib `http.server.ThreadingHTTPServer` (zero heavyweight web framework overhead, minimal RAM footprint, full SSE streaming support):

| Domain | Endpoints | Underlying Reused Service |
|---|---|---|
| **Lifecycle & Runtime** | `GET /v1/runtime/status`, `POST /v1/runtime/startup`, `GET /v1/runtime/profiles`, `POST /v1/runtime/switch`, `POST /v1/runtime/vision/enter`, `POST /v1/runtime/vision/exit`, `POST /v1/runtime/unload`, `POST /v1/runtime/shutdown` | `ModelProfileCatalog`, `StartupManager`, `InferenceEngine`, `LlamaCppBackend` |
| **Chat & Streaming** | `POST /v1/chat/stream` (SSE events: `status`, `token`, `done`, `error`), `GET /v1/conversations`, `POST /v1/conversations`, `DELETE /v1/conversations/{id}` | `InferenceEngine` (ACI, Vision guard, RAG, Exa, Memory extraction), local SQLite conversation store |
| **Personal Memory** | `GET /v1/memory/items`, `POST /v1/memory/items`, `PATCH /v1/memory/items/{id}`, `DELETE /v1/memory/items/{id}`, `GET /v1/memory/episodes`, `GET /v1/memory/rules`, `DELETE /v1/memory/rules/{id}` | `MemoryManager`, `LongitudinalMemoryStore`, `InteractionRuleEngine` |
| **People & Attribution** | `GET /v1/people`, `PATCH /v1/people/{id}`, `GET /v1/people/{id}/facts`, `POST /v1/people/{id}/confirm` | `PersonRegistry`, `OWNER_CONFIRMED` vs `SELF_CLAIMED` attribution |
| **Knowledge & RAG** | `GET /v1/knowledge/documents`, `POST /v1/knowledge/ingest`, `DELETE /v1/knowledge/documents/{id}`, `POST /v1/knowledge/search` | `RagIndexStore`, `MultimodalKnowledgeIngestor`, `EmbeddingGemma-300M` |
| **Research (Exa)** | `GET /v1/research/status`, `POST /v1/research/config`, `POST /v1/research/test`, `POST /v1/research/search` | `ExaSearchProvider`, `ExaApiKeyVault` (DPAPI), `QuerySanitizer` |
| **Settings & Telemetry** | `GET /v1/settings`, `PATCH /v1/settings`, `GET /v1/runtime/events` | `app_config.json`, `runtime_model_pref.json`, `ProcessRegistry` |

---

## 4. Incremental Migration & Feature Parity Plan

1. **Phase 2A:** Build `core/process_registry.py` + `core/local_api_server.py` + automated security & parity unit tests.
2. **Phase 2B:** Scaffold `apps/desktop-tauri/` (Tauri 2 + React + TypeScript + Vite + Tailwind CSS) with dark/light theme system and 6-view navigation (`Chat`, `Memory`, `People`, `Knowledge`, `Research`, `Settings`).
3. **Phase 2C:** Connect live SSE streaming chat, startup progress screen with Gemma-First primary boot & Qwen fallback banner, model selector with live Full-VRAM/Hybrid status + RAM/VRAM preflight, and image attachment with Vision profile switch flow.
4. **Phase 2D:** Complete Memory, People, Knowledge/RAG, Exa Research, and Settings management views wired to live APIs (zero decorative dead buttons).
5. **Phase 2E:** Package standalone Windows executable & installer (`CASSANDRA.exe` + Start Menu & Desktop shortcuts), preserving `desktop/main.py` (PySide6) completely untouched as fallback.
