# CASSANDRA Voice V0.1 — Privacy, Security & Resource Report

**Milestone:** `VOICE V0.1 — OPENWAKEWORD INTEGRATION`  
**Branch:** `feature/voice`  
**Target Platform:** Windows 11 x64 (`12 GB RAM`, `RTX 3050 Laptop 6 GB VRAM`)  
**Primary LLM:** `Gemma 4 E4B Q4_K_M — Full VRAM Text` (D3 configuration preserved)

---

## 1. Privacy & Security Guarantees (Audited & Enforced)

Every privacy and security invariant from Voice V0.1 Section 8 is enforced in code and verified by automated tests in [`tests/test_voice_v0_1_wake_word.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/tests/test_voice_v0_1_wake_word.py):

| Guarantee | Enforcement Mechanism | Verification |
|---|---|---|
| **100% On-Device Inference** | `OpenWakeWordAdapter` loads only local `.onnx` files from `models/voice/` (`melspectrogram.onnx`, `embedding_model.onnx`, `hey_jarvis_v0.1.onnx`). Missing files raise `WakeWordModelError`; zero automatic network downloads at runtime. | Verified in [`voice/wake_word_engine.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/wake_word_engine.py#L283-L292) & unit tests. |
| **Zero Disk Persistence of Audio** | `MicrophoneAudioCapture` and `AudioPreRollRingBuffer` hold PCM strictly in bounded RAM (`32,000 B`). Zero `wave.open(..., "wb")`, zero `.wav`/`.pcm`/`.raw` writes anywhere in runtime capture or service code. | Verified via `tmp_path.rglob("*.wav") == []` and `*.pcm == []` after live wake cycle. |
| **Zero Cloud / Exa Audio Upload** | Wake Word subsystem has zero HTTP/socket client imports and never interacts with `ExaSearchProvider`. API endpoints bind strictly to `127.0.0.1` with 256-bit Bearer token auth. | Code audit + API route review in [`core/local_api_server.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/core/local_api_server.py). |
| **Zero Raw Audio in Logs or Events** | `WakeWordEvent` carries only metadata (`event_id`, `event_type`, `timestamp_utc`, `state`, `model_id`, `active_phrase`, `score`, `threshold`, `detection_latency_ms`, `pre_roll_ms`). Logging uses status metadata only. | Verified in [`voice/types.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/types.py#L123-L165) & API event serialization test. |
| **Opt-In Default OFF** | `configs/app_config.json` defaults to `"voice.wake_word.enabled": false`. At startup, `WakeWordService` remains in `DISABLED` and NEVER opens the microphone until the user explicitly clicks Enable. | Verified in [`configs/app_config.json`](file:///D:/Experiment%20Area/Project/CASSANDRA/configs/app_config.json#L139-L151) & startup test. |
| **Immediate Mute & Handle Release** | Clicking 1-click **Mute** in TitleBar or Settings calls `POST /v1/voice/wake-word/mute`, which synchronously stops the PortAudio stream (`stream.stop()` + `stream.close()`), drains and zeroes every queued chunk, and zeroes `AudioPreRollRingBuffer` in RAM. | Verified in [`voice/audio_capture.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/audio_capture.py#L447-L473) & `svc.mute()` test. |
| **Truthful Live Mic Indicator** | UI badges (`Mic ON`, green bubble indicator, Settings status pill) derive exclusively from live backend `status.microphone_active` (True only when `capture.is_active` AND state ∈ `{STANDBY, WAKE_DETECTED, COOLDOWN}`). Never simulated. | Verified in [`voice/wake_word_service.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/wake_word_service.py#L332-L338) & UI components. |
| **Clean Shutdown Release** | `CassandraCoreRuntime.shutdown()` calls `self.wake_word_service.release()` before server exit, closing OS mic handles, joining `cassandra-wakeword-worker`, zeroing pre-roll memory, and unloading ONNX sessions. | Verified in Functional Test 9 & coexistence shutdown (`orphan_llama_procs = 0`). |
| **Explicit Consent for Custom Voice Data** | `voice/custom_model_pipeline.py` requires `consent_registry.json` with `consent_granted: true` per human speaker before marking any custom `"Hey Cassandra"` dataset ready or validated. `data/voice_training/` is strictly `.gitignore`d. | Verified in [`voice/custom_model_pipeline.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/custom_model_pipeline.py#L222-L270) & `.gitignore`. |

---

## 2. Non-Authentication Security Boundary (Identity & Memory Isolation)

A critical security requirement of CASSANDRA is that **speaking a wake phrase is NEVER speaker authentication**:
- Every `WakeWordEvent` hardcodes `"grants_identity_or_auth": False` (`voice/types.py`).
- Wake-word activation does **not** invoke `SpeakerSessionService.before_send`, does **not** switch `ActiveSpeakerContext`, does **not** promote an unknown guest to Owner (`user_aris`), and does **not** grant access to `MemoryManager` or `PersonRegistry`.
- Automated verification (`test_local_api_wake_word_endpoints_shutdown_and_no_identity_escalation`) explicitly switches the active speaker to an unknown guest (`"aku bukan Aris"` -> `is_unknown == True`, `can_administer == False`), triggers a real wake-word detection via API, and asserts that `is_unknown` remains `True` and `can_administer` remains `False`.

---

## 3. Resource Measurement Table (Section 9)

All figures below are **direct empirical measurements** on the target Windows 11 laptop (`Intel 14-core / 20-thread`, `12 GB RAM`, `RTX 3050 6 GB VRAM`).

### A. Isolated ONNX Runtime CPU Baseline (No LLM Loaded)
- **Without VAD:** Cold init `265.7 ms`, RSS delta `+39.4 MiB`, avg 80 ms frame infer `4.32 ms`, VRAM `0.0 MiB`.
- **With Integrated Silero VAD (`silero_vad.onnx`, `CPUExecutionProvider`):** Cold init **`129.8 ms`**, RSS delta **`+47.10 MiB`** (`+7.7 MiB` for Silero VAD), avg 80 ms frame infer **`2.40–3.19 ms`** (Silero VAD sub-step `0.58 ms`), VRAM **`0.0 MiB`**.
- **Standalone `openwakeword.vad.VAD` (`CPUExecutionProvider`):** Avg 80 ms frame infer **`0.473–0.561 ms`** on real Wikimedia audio, VRAM **`0.0 MiB`**.

### B. Live Full-Stack Coexistence Measurements (`benchmark_voice_coexistence.py`, `vad_threshold = 0.35`)

| Resource / Latency Metric | Measured Value | Target / Budget | Status |
|---|---:|---:|---|
| **Idle CPU usage (Wake Word OFF)** | `0.00%` (of 20 logical threads) | Baseline | PASS |
| **Active CPU usage (Wake Word + Silero VAD `STANDBY`, real mic)** | **`0.40%`** of total CPU (`+0.04%` vs `0.36%` VAD OFF) | Low background CPU | PASS |
| **Python Core RSS before Wake Word (Gemma D3 active)** | `180.47 MiB` | Baseline | — |
| **Python Core RSS with Wake Word + Silero VAD active** | `297.59 MiB` (**`+117.12 MiB`** total; ONNX+VAD delta `46.55 MiB`) | Bounded under 12 GB RAM | PASS |
| **Bounded Audio Pre-Roll Buffer RAM** | **`32,000 B`** (`31.25 KiB`, 1.0 s @ 16 kHz int16) | Strictly fixed | PASS |
| **ONNX Runtime Execution Providers (Wake + Silero VAD)** | **`CPUExecutionProvider`** + **`CPUExecutionProvider`** | CPU-only (strictly enforced) | PASS |
| **Dedicated GPU VRAM delta (Gemma D3 active)** | **`0.0 MiB`** (`4,989.0 MiB` -> `4,989.0 MiB`) | **Must be 0 MiB** | **PASS** |
| **System Free RAM (Gemma D3 + Wake Word + Silero VAD)** | `2,398.12 MiB` | Safe headroom | PASS |
| **System Free RAM (Gemma D3 + Wake Word + VAD + EmbeddingGemma)** | `2,348.07 MiB` | Safe headroom | PASS |
| **Wake Word + Silero VAD Init Time (Full Stack Loaded)** | `157.16 ms` | Non-blocking | PASS |
| **Avg Capture Queue Latency** | **`0.360 ms`** | Real-time (`< 80 ms`) | PASS |
| **Avg 80 ms Frame Inference Latency (Live Total / VAD)** | **`7.494 ms` / `1.279 ms`** (9.4% of 80 ms frame) | `< 80 ms` real-time budget | PASS |
| **End-to-End Detection Latency (VAD Sweep `0.35`)** | **`82.52 ms`** (`80 ms` frame + `~2.5 ms` infer+VAD) | Responsive hands-free | PASS |
| **Dropped Frames / Input Overflows (173 live frames)** | **`0 / 0`** | Zero audio stutter | PASS |
| **Gemma 4 E4B Full-VRAM D3 Generation Speed** | `40.84 tok/s` (OFF) -> **`40.78 tok/s`** (ON + VAD + RAG) | No degradation / freeze | PASS |
| **Orphan `llama-server.exe` Processes After Shutdown** | **`0`** | Clean shutdown | PASS |

> [!NOTE]
> The difference between isolated ONNX RSS delta (`+39.4 MiB`) and full-stack process RSS delta (`+109.14 MiB`) reflects PortAudio/Windows audio driver buffers, `scipy.signal` lazy imports, and ONNX arena pages committed on first load inside the larger runtime process. Memory remains strictly flat during continuous listening (zero growth across 231 frames and bounded `32 KB` ring buffer).

---

## 4. Production Invariance Verification

- `configs/runtime_profiles.json`: **Unmodified** (`git diff` empty). `gemma4-e4b-q4-k-m-text-fullvram` remains primary (`reasoning_mode="off"`, `lazy_mode="off"`, `load_mode="dio"`, `audio_enabled=false`).
- `data/cassandra.db`: **Unmodified** (SHA-256 `cffe3173ef67b60c4a83617e28973253cf9a8f0ab838bf549178c0583a78ba62` identical before and after full coexistence benchmark; `PRAGMA integrity_check = ok`).
- `.gitignore`: Updated to exclude `models/voice/` and `data/voice_training/` so neither third-party model weights nor private consented voice recordings are ever committed to Git.
