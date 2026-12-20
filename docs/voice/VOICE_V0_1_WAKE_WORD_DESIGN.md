# CASSANDRA Voice V0.1 — Wake Word Architecture & Design

**Milestone:** `VOICE V0.1 — OPENWAKEWORD INTEGRATION`  
**Branch:** `feature/voice`  
**Platform:** Windows 11 x64 (`Python 3.13.17`, Tauri 2 + React + TypeScript)  
**Primary Hardware:** Intel 14-core / 20-thread, 12 GB RAM (`11.71 GiB` usable), NVIDIA RTX 3050 Laptop 6 GB VRAM  
**Primary LLM:** `Gemma 4 E4B Q4_K_M — Full VRAM Text` (D3 configuration, strictly preserved)  
**Target Wake Phrase:** `"Hey Cassandra"` *(active runtime placeholder in V0.1: `hey_jarvis_v0.1.onnx` / `"Hey Jarvis"`, honestly labeled until a validated custom model exists)*

---

## 1. Architectural Vision & Scope Boundaries

Voice V0.1 introduces a **100% offline, CPU-only, opt-in local Wake Word subsystem** so the user can activate CASSANDRA hands-free without clicking a microphone button.

### Scope Enforced in V0.1 (Including Built-in Silero VAD Amendment)
- **Included:** Local microphone capture, explicit resampling to `16 kHz mono int16`, bounded in-memory pre-roll buffer, CPU-only ONNX `openWakeWord` inference + **integrated Silero VAD wake-word filter (`Model(vad_threshold=...)`, `CPUExecutionProvider`)**, preserved standalone `openwakeword.vad.VAD` facade ([`voice/vad.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/vad.py)) for future voice interaction, explicit 6-state lifecycle machine, authenticated loopback HTTP + SSE events, Tauri 2 UI controls & live indicators, and a local custom `"Hey Cassandra"` dataset/consent/evaluation preparation pipeline.
- **Strictly Excluded (Future Milestones):** Full speech endpointing (speech start/silence tracking/end-of-utterance/natural pause guard), Speech-to-Text (STT), Text-to-Speech (TTS), Speaker Recognition / Voice Biometrics, and native Gemma multimodal audio input.
- **Dependency Policy:** Zero separate VAD engines installed (`silero-vad`, `ten-vad`, `webrtcvad` are NOT installed); CASSANDRA reuses `openWakeWord`'s integrated Silero VAD (`silero_vad.onnx`) exclusively unless future benchmark evidence proves it insufficient.
- **Invariants Preserved:**
  - `configs/runtime_profiles.json` and Gemma 4 E4B Full-VRAM D3 settings remain untouched.
  - Zero GPU / CUDA / VRAM allocation by the wake-word or Silero VAD subsystem (`0.0 MiB` dedicated VRAM delta).
  - Canonical `data/cassandra.db`, `PersonRegistry`, `SpeakerSessionService`, `MemoryManager`, `RagIndexStore`, and Exa tooling remain strictly isolated from wake-word activation.

---

## 2. Pre-Implementation Audit Summary

Before writing any code on `feature/voice` (branched from `development` commit `31e2de0`), the existing CASSANDRA stack was audited:

| Subsystem | Observed State Before Voice V0.1 | Design Decision |
|---|---|---|
| Desktop Frontend | Tauri 2 + React 19 + TypeScript (`apps/desktop-tauri/`) | Reuse existing loopback `apiRequest` & `EventSource`/fetch SSE pattern; add compact Wake Word settings, 1-click TitleBar Mute, and FloatingBubble live mic indicator. |
| Desktop Backend IPC | Rust `src-tauri/src/lib.rs` spawns Python `core/local_api_server.py` on `127.0.0.1:<ephemeral>` with 256-bit Bearer token & Windows `KillOnCloseJob`. | Host the isolated `voice/` worker inside `CassandraCoreRuntime` (zero extra sidecar process overhead) and register `wake_word_service.release()` in `runtime.shutdown()`. |
| Existing Audio / Mic Stack | None (`sounddevice`, `pyaudio`, `openwakeword` not installed; zero mic access in Rust or JS). | Establish `voice/audio_capture.py` as the **single authoritative microphone owner** in CASSANDRA (eliminates duplicate OS capture streams). |
| Windows Mic Hardware | `Microphone Array (Realtek(R) Audio)` native rates: `48,000 Hz` (WASAPI) and `44,100 Hz` (MME/DirectSound), 2 channels; MME mapper accepts `16,000 Hz`. | Probe `16 kHz` support safely, fall back automatically to native hardware rate (`48 kHz` / `44.1 kHz`), and resample explicitly with `scipy.signal.resample_poly`. |
| Python 3.13 + ONNX | `Python 3.13.17` (`win_amd64`), no `tflite-runtime` wheels for 3.13. | Use `onnxruntime==1.32.0` (`CPUExecutionProvider` enforced) + `openwakeword==0.6.0` (`inference_framework="onnx"`). |
| Process & Resource Monitoring | `RuntimeProcessRegistry` (`data/runtime_pids.json`) tracks core/LLM/embedding PIDs and metadata events. | Record metadata-only `wake_word_detected` events into `RuntimeProcessRegistry` (zero raw audio). |

---

## 3. Isolated Subsystem Layout & Clean Abstraction

All wake-word logic lives strictly inside the isolated [`voice/`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/__init__.py) package. External callers (`core/local_api_server.py`, Tauri UI, future VAD/STT) depend **only** on `WakeWordEngine`, `WakeWordStatus`, and `WakeWordEvent`—never directly on `openwakeword` or `onnxruntime`.

```mermaid
flowchart LR
    Mic["Windows Microphone\n(WASAPI / DirectSound / MME)"]
    Cap["MicrophoneAudioCapture\n(voice/audio_capture.py)\nSingle Stream + resample_poly -> 16kHz int16"]
    Ring["AudioPreRollRingBuffer\nBounded 1.0s = 32,000 B RAM\nZero Disk Writes"]
    Worker["Dedicated Worker Thread\n(cassandra-wakeword-worker)\n80ms (1280-sample) Framing"]
    Adapter["OpenWakeWordAdapter\n(WakeWordModelAdapter)\nopenWakeWord + Built-in Silero VAD\nONNX CPUExecutionProvider ONLY"]
    SM["WakeWordService\n(WakeWordEngine)\n6-State Machine + Patience + Cooldown"]
    API["Local API Server\n127.0.0.1 + Bearer Auth\nREST + SSE /v1/voice/wake-word/*"]
    UI["Tauri 2 Frontend\nTitleBar Mute | FloatingBubble\nSettings Panel (Wake + VAD) | Wake Banner"]
    Future["Future Voice Interaction Milestone\nStandalone openwakeword.vad.VAD Speech Tracking\n-> Audio Buffer -> Gemma Native Audio / Future STT"]

    Mic --> Cap
    Cap --> Ring
    Cap --> Worker
    Worker --> Adapter
    Adapter --> SM
    SM --> API
    API --> UI
    SM -. "voice_handoff_placeholder\n(metadata only in V0.1)" .-> Future
```

### Core Modules Created
1. [`voice/types.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/types.py): `WakeWordState`, `WakeWordConfig` (including configurable `vad_threshold`), `AudioInputDevice`, `WakeWordEvent` (`grants_identity_or_auth=False` hardcoded invariant), `WakeWordMetrics` (including VAD CPU latency & provider), and `WakeWordStatus` (`vad_role_note: "wake_word_prediction_filter_only"`).
2. [`voice/audio_capture.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/audio_capture.py): `resample_to_16k_mono_int16`, `AudioPreRollRingBuffer`, `list_audio_input_devices`, `resolve_input_device`, and `MicrophoneAudioCapture`.
3. [`voice/vad.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/vad.py): Offline `silero_vad.onnx` availability helper (`ensure_openwakeword_silero_vad_available`) and thin `StandaloneSileroVAD` facade over `openwakeword.vad.VAD` (strict `CPUExecutionProvider` check; preserves standalone VAD for future Voice V0.2 without creating a second VAD implementation or implementing full endpointing yet).
4. [`voice/wake_word_engine.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/wake_word_engine.py): `WakeWordEngine` ABC, `WakeWordModelAdapter` ABC, `resolve_wakeword_model_spec` (honesty gate), and `OpenWakeWordAdapter` passing `vad_threshold` directly to `openwakeword.model.Model(...)` with strict `CPUExecutionProvider` verification on wake-word, preprocessor, and integrated Silero VAD sessions plus full VAD buffer/state reset on `reset()`.
5. [`voice/wake_word_service.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/wake_word_service.py): `WakeWordService(WakeWordEngine)` owning the 6-state machine, dedicated daemon worker thread, anti-duplicate trigger guard, live `vad_threshold` updates, and metadata-only pub/sub queues.
6. [`voice/custom_model_pipeline.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/custom_model_pipeline.py): Local dataset workspace initializer (`data/voice_training/hey_cassandra/`), `SpeakerConsentRecord`, dataset readiness auditor, ONNX embedding extractor, clip evaluator (supporting `vad_threshold` sweeps), and companion manifest writer.

---

## 4. Explicit Wake Word State Machine

`WakeWordService` enforces six explicit, observable states (never simulated on the frontend):

```mermaid
stateDiagram-v2
    [*] --> DISABLED : Default at startup (opt-in OFF)
    DISABLED --> INITIALIZING : start() / Enable
    INITIALIZING --> STANDBY : ONNX CPU loaded & mic opened
    INITIALIZING --> ERROR : Missing model / Mic denied / Busy
    STANDBY --> WAKE_DETECTED : score >= threshold for patience_frames
    WAKE_DETECTED --> COOLDOWN : Hold window elapsed (0.35s)
    COOLDOWN --> STANDBY : Cooldown elapsed (default 2.0s) & buffer reset
    STANDBY --> DISABLED : stop() / mute() / release()
    WAKE_DETECTED --> DISABLED : stop() / mute() / release()
    COOLDOWN --> DISABLED : stop() / mute() / release()
    STANDBY --> ERROR : Inference or stream failure
    ERROR --> INITIALIZING : Retry start() / switch device
    ERROR --> DISABLED : stop() / release()
```

### Anti-Duplicate Trigger Protection
A single spoken wake phrase spans multiple 80 ms openWakeWord sliding windows. To guarantee **one utterance produces exactly one activation**:
1. **Consecutive Patience (`patience_frames = 2`):** Two consecutive 80 ms frames must meet `score >= threshold` before triggering.
2. **Immediate Internal Buffer Reset:** Upon entering `WAKE_DETECTED`, `adapter.reset()` flushes openWakeWord's internal mel-spectrogram and embedding rolling buffers immediately.
3. **Hold + Cooldown Window (`wake_detected_hold_seconds = 0.35s`, `cooldown_seconds = 2.0s` default):** While in `WAKE_DETECTED` and `COOLDOWN`, audio capture continues keeping the pre-roll ring buffer fresh without emitting detections. Exiting `COOLDOWN` calls `adapter.reset()` again before re-entering `STANDBY`.
4. **Handoff Placeholder:** Every `wake_detected` event is paired with a clearly labeled `voice_handoff_placeholder` event (`handoff_status: "placeholder_no_stt"`, `pre_roll_ms: <= 1000`), marking the exact handoff boundary for future STT integration without running any STT in V0.1.

---

## 5. Audio Capture & Resampling Pipeline

- **Single Stream Rule:** `MicrophoneAudioCapture` holds a re-entrant lock and allows at most one active `sounddevice.InputStream`. Switching devices closes the previous OS handle before opening the new one.
- **Explicit Sample-Rate Normalization:**
  - Probes `sd.check_input_settings(device, samplerate=16000, channels=1, dtype="float32")`.
  - If unsupported (typical for Windows WASAPI `48 kHz` or MME `44.1 kHz` multi-channel mics), opens at native sample rate and downmixes + resamples every callback chunk explicitly via `scipy.signal.resample_poly(mono, up, down)` using `math.gcd(dst_sr, src_sr)` into `16,000 Hz mono int16`.
- **Bounded Real-Time Queue:** `queue.Queue(maxsize=32)` (~2.56 seconds max backlog). Under temporary CPU spikes, oldest chunks are dropped cleanly (`dropped_frames` incremented) so memory never grows unboundedly.
- **Bounded Pre-Roll Ring Buffer:** `AudioPreRollRingBuffer` allocates a fixed `16,000 × 1.0s × 2 bytes = 32,000 bytes` (`31.25 KiB`) `np.int16` buffer. On `stop()`, `mute()`, or `release()`, `clear()` immediately zeroes every sample in RAM.
- **Immediate Handle Release:** `close()` calls `stream.stop()` and `stream.close()`, drains and zeroes every queued chunk, and sets `microphone_active = False` synchronously.

---

## 6. Authenticated Local API, SSE & Tauri 2 UI Integration

All endpoints are hosted in [`core/local_api_server.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/core/local_api_server.py) behind the existing `127.0.0.1` loopback binding and 256-bit Bearer token:

| Method & Path | Purpose |
|---|---|
| `GET /v1/voice/wake-word/status` | Returns truthful backend `WakeWordStatus`, live `microphone_active`, active/placeholder phrase metadata, and operational metrics. |
| `GET /v1/voice/wake-word/devices` | Enumerates local Windows audio input devices (deduplicated preferring WASAPI > DirectSound > MME) without opening any stream. |
| `GET /v1/voice/wake-word/events` | Returns recent metadata-only wake events (`?stream=1` opens an authenticated SSE stream with `event: status`, `event: wake_event`, and keepalive `event: ping`). |
| `POST /v1/voice/wake-word/enable` | Opt-in enable; initializes ONNX CPU model, opens microphone, enters `STANDBY`, persists `enabled: true` to `configs/app_config.json`. |
| `POST /v1/voice/wake-word/disable` | Stops worker, releases OS mic handle, zeroes pre-roll buffer, persists `enabled: false`. |
| `POST /v1/voice/wake-word/mute` | Supports `{"muted": true/false}` for immediate 1-click mute (releases OS mic handle immediately while preserving user opt-in setting). |
| `PATCH /v1/voice/wake-word/config` | Live-updates `threshold`, `cooldown_seconds`, `device_index`/`device_name`, or `use_default_device` (only restarts stream when device changes). |

### Tauri 2 UI Controls Added
- [`apps/desktop-tauri/src/components/SettingsView.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/SettingsView.tsx): Compact **Voice Wake Word (Offline CPU)** panel with Enable/Disable toggle, immediate Mute/Unmute button, truthful state & `Mikrofon Aktif/Mati` badges, explicit yellow placeholder notice (`"Hey Jarvis"` ≠ `"Hey Cassandra"`), device dropdown + Refresh, Threshold (`0.20–0.90`) & Cooldown (`0.5s–10.0s`) controls, and last wake detection metadata.
- [`apps/desktop-tauri/src/components/TitleBar.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/TitleBar.tsx): Persistent live `Mic ON` / `Mic Muted` / `Mic Err` status badge + 1-click immediate Mute toggle whenever Wake Word is enabled.
- [`apps/desktop-tauri/src/components/FloatingBubble.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/FloatingBubble.tsx) & [`apps/desktop-tauri/src/App.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/App.tsx): Live green mic dot on collapsed bubble, auto-expand on real `wake_detected` SSE event, and brief non-intrusive wake detection banner.

---

## 7. Custom `"Hey Cassandra"` Preparation & Honesty Architecture

Because `openWakeWord` does not ship an official pre-trained `"Hey Cassandra"` ONNX model, `resolve_wakeword_model_spec()` enforces a hard machine-readable honesty gate:
1. Default V0.1 configuration uses `hey_jarvis_v0.1.onnx` labeled explicitly as `is_placeholder_model: true`, `custom_model_validated: false`, `active_phrase: "Hey Jarvis"`, `target_phrase: "Hey Cassandra"`.
2. Even if `model_id="hey_cassandra"` is requested, the adapter refuses to claim `"Hey Cassandra"` is active unless `models/voice/custom/hey_cassandra_v0.1.onnx` AND `models/voice/custom/hey_cassandra_v0.1.manifest.json` both exist with:
   - `validation_passed: true`
   - `contains_consented_real_audio: true` (enforcing explicit consent in `data/voice_training/hey_cassandra/consent_registry.json` — never synthetic-only)
   - `sufficient_negative_hours_for_fah_claim: true` (`>= 1.0 hour` negative evaluation audio)
   - `true_positive_rate >= 0.90` and `false_activations_per_hour <= 0.50`.
3. `voice/custom_model_pipeline.py` provides ready-to-use local CLI actions (`python -m voice.custom_model_pipeline init` / `audit`) plus CPU-only embedding extraction and ONNX evaluation helpers for the future custom training milestone.

---

## 8. Built-in Silero VAD vs. Future Speech Endpointing & Extensibility

### Crucial Distinction
1. **Current Milestone (`VOICE V0.1`):**
   - Pipeline: `Microphone → Audio preprocessing → openWakeWord + integrated Silero VAD → Wake Word event → Tauri UI`.
   - `openwakeword.model.Model(vad_threshold=...)` runs Silero VAD per 80 ms frame and checks `max(vad.prediction_buffer[-7:-4]) >= vad_threshold` (~0.32–0.56 s lookback aligned to openWakeWord's acoustic window).
   - **Role:** Strictly a **wake-word prediction filter** suppressing non-speech acoustic noise (rain, typing, static, ambient room hum). It is **NOT** a speech endpointing engine.
2. **Future Voice Interaction Milestone (`VOICE V0.2+`):**
   - Pipeline: `Microphone → Audio capture → VAD speech tracking (openwakeword.vad.VAD) → Audio buffer → Gemma native audio / future STT integration`.
   - Uses [`StandaloneSileroVAD`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/vad.py) (`openwakeword.vad.VAD`) as the initial speech-activity candidate before evaluating any alternative VAD engine.
   - Will require dedicated endpointing state logic:
     - Speech start detection
     - Continuous speech tracking
     - Silence duration tracking
     - End-of-utterance decision
     - Protection against cutting off natural speaking pauses
   - Consumes `AudioPreRollRingBuffer.snapshot_int16()` from RAM on `voice_handoff_placeholder` so initial words after the wake phrase are never clipped, without opening a second microphone stream.
3. **Speaker Verification (Strictly Separate):** Wake-word events always set `grants_identity_or_auth = False`. Future voice biometrics must run as a separate verification stage producing explicit `IdentitySignal` evidence for `SpeakerSessionService`.
4. **Engine Swappability:** Replacing `openWakeWord` later requires only implementing `WakeWordModelAdapter` (`load`, `score_frame`, `reset`, `unload`) with zero changes to `WakeWordService`, HTTP/SSE contracts, or Tauri UI.
