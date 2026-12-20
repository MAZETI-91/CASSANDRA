# CASSANDRA Voice V0.1 — openWakeWord Integration Report

**Milestone:** `VOICE V0.1 — OPENWAKEWORD INTEGRATION`  
**Branch:** `feature/voice` (branched from `development` `31e2de0`)  
**Target Platform:** Windows 11 x64 (`Python 3.13.17`, Tauri 2 + React 19 + TypeScript)  
**Primary LLM:** `Gemma 4 E4B Q4_K_M — Full VRAM Text` (D3 configuration preserved verbatim)

---

## 1. Executive Status

| Area | Status | Notes |
|---|---|---|
| Isolated `voice/` Subsystem | **COMPLETE** | `types.py`, `audio_capture.py`, `vad.py`, `wake_word_engine.py`, `wake_word_service.py`, `custom_model_pipeline.py` |
| ONNX Runtime CPU-Only Integration | **COMPLETE** | `onnxruntime==1.32.0` (`CPUExecutionProvider` enforced, `0.0 MiB` VRAM) + `openwakeword==0.6.0` |
| Built-in Silero VAD (`Model(vad_threshold=...)` & `openwakeword.vad.VAD`) | **COMPLETE** | Reuses bundled openWakeWord `silero_vad.onnx` on `CPUExecutionProvider` (default `vad_threshold = 0.35`, configurable `0.00–0.85`). **Zero extra VAD dependencies** (`silero-vad`, `ten-vad`, `webrtcvad` NOT installed). Standalone `openwakeword.vad.VAD` preserved via [`voice/vad.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/vad.py). |
| Windows Mic Capture & Resampling | **COMPLETE** | Single PortAudio stream via `sounddevice==0.5.6`, explicit `scipy.signal.resample_poly` to `16 kHz mono int16` |
| Authenticated Local API & SSE | **COMPLETE** | 7 endpoints under `/v1/voice/wake-word/*` (including live `vad_threshold` patching) + `runtime.shutdown()` release hook |
| Tauri 2 UI Controls & Indicators | **COMPLETE** | Settings panel (Wake Word + Silero VAD filter toggle/slider), 1-click TitleBar Mute + live `Mic ON` badge, FloatingBubble auto-expand, wake banner (`tsc && vite build` PASS) |
| Custom `"Hey Cassandra"` Model | **PREPARED / NOT YET TRAINED** | Placeholder model `hey_jarvis_v0.1.onnx` (`"Hey Jarvis"`) is active and **explicitly labeled as a placeholder**. Custom training workspace, consent registry, and validation gates are implemented; custom model is NOT claimed ready until consented real + synthetic training passes `>= 1h` negative testing. |
| Automated Functional & Regression Suite | **PASS (`33 / 33`)** | All 10 Voice V0.1 functional tests + integrated/standalone Silero VAD + dependency policy + privacy/security/honesty + Local API + Gemma D3 + Identity + ACI Polish 1 |
| Live Full-Stack Coexistence | **PASS** | Gemma 4 E4B Full-VRAM D3 + EmbeddingGemma-300M CPU + Live Windows Mic openWakeWord + Silero VAD (`0.0 MiB` VRAM delta, `0` dropped frames, `0` orphan processes) |

---

## 2. Python 3.13 Compatibility & Installed Dependencies

All dependencies installed into `D:\Experiment Area\Project\CASSANDRA\.venv` using native Windows x64 wheels with **zero CUDA runtime packages** and **zero `tflite-runtime` dependency**:

| Package | Installed Version | Role in Voice V0.1 |
|---|---|---|
| `Python` | `3.13.17` (`win_amd64`) | Host runtime (existing CASSANDRA `.venv`) |
| `onnxruntime` | `1.32.0` | CPU-only ONNX inference (`providers=["CPUExecutionProvider"]` verified at load time) |
| `openwakeword` | `0.6.0` | Mel-spectrogram + Google speech embedding + wake-word classifier (`inference_framework="onnx"`) |
| `sounddevice` | `0.5.6` | Local Windows PortAudio capture (WASAPI / DirectSound / MME) |
| `scipy` | `1.18.1` | Polyphase resampling (`scipy.signal.resample_poly`) from 48 kHz / 44.1 kHz to 16 kHz |
| `numpy` | `2.5.5` | Bounded int16 audio framing and pre-roll ring buffer |
| `scikit-learn` | `1.10.0` | Required by openWakeWord package internals & custom pipeline helpers |

---

## 3. Model Artifacts, Integrity & Licensing Audit

Downloaded once from official `dscripka/openWakeWord` release `v0.5.1` to local gitignored directory `models/voice/openwakeword/` (total `5.24 MiB`; `silero_vad.onnx` also synced offline into `openwakeword/resources/models/silero_vad.onnx`):

| Artifact | Size (Bytes) | SHA-256 | Role | License |
|---|---:|---|---|---|
| `melspectrogram.onnx` | `1,087,958` | `ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f` | Shared audio mel-spectrogram feature extractor | Pre-trained weight: **CC BY-NC-SA 4.0** (framework code: Apache-2.0) |
| `embedding_model.onnx` | `1,326,578` | `70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f` | Shared Google speech embedding extractor | Pre-trained weight: **CC BY-NC-SA 4.0** (framework code: Apache-2.0) |
| `hey_jarvis_v0.1.onnx` | `1,271,370` | `94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb` | **Placeholder / test wake-word classifier (`"Hey Jarvis"`)** | Pre-trained weight: **CC BY-NC-SA 4.0** (non-commercial test only) |
| `silero_vad.onnx` | `1,807,522` | `a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28` | Built-in openWakeWord Silero VAD (integrated wake-word filter + preserved standalone `openwakeword.vad.VAD`) | Upstream `snakers4/silero-vad`: **MIT License** |

### Licensing Implications (Important for Distribution)
1. **openWakeWord source code** is licensed under **Apache-2.0**.
2. **Pre-trained openWakeWord model weights** (`hey_jarvis_v0.1.onnx`, `melspectrogram.onnx`, `embedding_model.onnx`) carry **CC BY-NC-SA 4.0** (Non-Commercial, ShareAlike) restrictions because their upstream training data includes non-commercial corpora.
3. Consequently:
   - `models/voice/` is excluded via `.gitignore` (weights are not committed into the repository).
   - `hey_jarvis_v0.1.onnx` is explicitly treated as a **local non-commercial placeholder/test model**.
   - Any future commercial distribution of `"Hey Cassandra"` requires custom-trained classifier weights (and auditing upstream feature-extractor licensing if distributing commercially).

---

## 4. Files Created & Modified

### New Files (Isolated Voice Subsystem, Tests, Benchmarks, Docs)
- [`voice/__init__.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/__init__.py)
- [`voice/types.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/types.py)
- [`voice/audio_capture.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/audio_capture.py)
- [`voice/vad.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/vad.py)
- [`voice/wake_word_engine.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/wake_word_engine.py)
- [`voice/wake_word_service.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/wake_word_service.py)
- [`voice/custom_model_pipeline.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/custom_model_pipeline.py)
- [`tests/test_voice_v0_1_wake_word.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/tests/test_voice_v0_1_wake_word.py)
- [`scripts/evaluate_voice_wake_word.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/scripts/evaluate_voice_wake_word.py)
- [`scripts/benchmark_voice_coexistence.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/scripts/benchmark_voice_coexistence.py)
- `docs/voice/` (4 deliverable reports)

### Minimal Integration Edits
- [`configs/app_config.json`](file:///D:/Experiment%20Area/Project/CASSANDRA/configs/app_config.json): Added default-OFF `"voice": {"wake_word": {"enabled": false, ...}}`.
- [`core/local_api_server.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/core/local_api_server.py): Wired `WakeWordService`, 7 authenticated `/v1/voice/wake-word/*` routes (including SSE), `/v1/runtime/status` snapshot, and `shutdown()` cleanup.
- [`apps/desktop-tauri/src/types.ts`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/types.ts) & [`apps/desktop-tauri/src/api.ts`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/api.ts): Typed Wake Word status/device/event contracts & SSE stream helper.
- [`apps/desktop-tauri/src/components/SettingsView.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/SettingsView.tsx), [`TitleBar.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/TitleBar.tsx), [`FloatingBubble.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/components/FloatingBubble.tsx), [`App.tsx`](file:///D:/Experiment%20Area/Project/CASSANDRA/apps/desktop-tauri/src/App.tsx): Settings controls, 1-click immediate mute, live backend-driven mic indicators, auto-expand on wake event, and explicit placeholder notice.
- [`.gitignore`](file:///D:/Experiment%20Area/Project/CASSANDRA/.gitignore): Ignored `models/voice/` and `data/voice_training/`.

---

## 5. Automated Verification Results

### Pytest Suite (`33 / 33 PASSED` in `52.89 s`)
Command:
```powershell
.venv\Scripts\python.exe -m pytest -q tests/test_voice_v0_1_wake_word.py tests/test_local_api_server.py tests/test_gemma_primary_runtime.py tests/test_tauri_identity_and_memory_restoration.py tests/test_aci_polish_1_perspective_and_closings.py
```

All 10 required Voice V0.1 functional scenarios + Built-in Silero VAD invariants verified in [`tests/test_voice_v0_1_wake_word.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/tests/test_voice_v0_1_wake_word.py):
1. **Enable Wake Word** (`DISABLED -> INITIALIZING -> STANDBY`, default OFF at startup) — **PASS**
2. **Disable Wake Word** (`STANDBY -> DISABLED`, mic closed & pre-roll zeroed) — **PASS**
3. **Start Microphone Capture** (explicit `48 kHz` & `44.1 kHz` -> `16 kHz mono int16` resampling + 32 KB pre-roll) — **PASS**
4. **Stop Capture & Immediate Mute / Unmute** (OS handle released immediately) — **PASS**
5. **Detect Supported Wake Phrase** (`wake_detected` + `voice_handoff_placeholder` events emitted) — **PASS**
6. **Prevent Duplicate Triggers** (6 consecutive high-scoring frames produce exactly 1 event via patience + buffer reset + cooldown) — **PASS**
7. **Handle Mic Unavailable / Permission Denied** (enters `ERROR` cleanly with Indonesian user message, no crash) — **PASS**
8. **Handle Model Load Failure** (enters `ERROR` cleanly when ONNX fails to load, no crash) — **PASS**
9. **Handle Shutdown While Listening** (`runtime.shutdown()` releases stream, zero dangling workers, zero WAV/PCM files) — **PASS**
10. **Re-Enable After Disabling** (resumes `STANDBY` cleanly with fresh stream) — **PASS**
- **Built-in Silero VAD & Policy Invariants:** `silero_vad.onnx` offline availability, integrated `Model(vad_threshold=0.35)` strict `CPUExecutionProvider`, live `set_vad_threshold`, VAD state/buffer flush on `reset()`, preserved standalone `openwakeword.vad.VAD` (`StandaloneSileroVAD`) scoring silence low vs real Indonesian speech high on `CPUExecutionProvider`, and zero forbidden external VAD packages (`silero_vad`, `webrtcvad`, `ten_vad` all absent) — **ALL PASS**.
- **Extra Verified Invariants:** Real `OpenWakeWordAdapter` ONNX CPU-only execution (`CPUExecutionProvider`), non-authentication security (guest speaker remains `is_unknown=True` & `can_administer=False` after wake trigger), custom `"Hey Cassandra"` honesty gate (refuses synthetic-only validation), and `configs/runtime_profiles.json` Gemma D3 invariance — **ALL PASS**.

### Frontend & Standalone Desktop Binary Build
- `apps/desktop-tauri`: TypeScript typecheck and Vite bundle succeeded cleanly (`0` errors, `dist/assets/index-D6Q5zaBk.js` `381.42 kB`).
- `apps/desktop-tauri/src-tauri`: Tauri 2 Rust release binary relinked cleanly with updated Silero VAD UI assets and packaged to `%LOCALAPPDATA%\CASSANDRA\CASSANDRA.exe` and `dist/windows/CASSANDRA/CASSANDRA.exe`.

---

## 6. Known Limitations & Remaining Work for `"Hey Cassandra"`

1. **Placeholder Phrase Active (`"Hey Jarvis"` ≠ `"Hey Cassandra"`):** Voice V0.1 runs `hey_jarvis_v0.1.onnx` strictly as a placeholder/test model. Users see an explicit yellow notice in Settings and metadata (`is_placeholder_model: true`).
2. **Custom `"Hey Cassandra"` Training Requires Consented Real Audio:** Before enabling `"Hey Cassandra"`, Aris and explicitly consented speakers (covering Indonesian and mixed Indonesian-English accents) must populate `data/voice_training/hey_cassandra/` with recorded consent in `consent_registry.json`, train an openWakeWord ONNX classifier combining synthetic + consented real samples + Indonesian negatives, and pass `>= 1.0 hour` real negative evaluation (`TPR >= 0.90`, `FAH <= 0.50`).
3. **Evaluation Negative Audio Duration (`7.25 min`):** The current detection sweep evaluated `434.73 s` (`7.25 min`) of negative audio and observed 2 false activations on continuous layered negative streams where English TTS read Indonesian text over piano/typing. Long-duration (`>= 1 hour`) real Indonesian background testing is deferred until the custom `"Hey Cassandra"` model is trained.
4. **No STT / TTS / Voice Biometrics Yet:** By design, `voice_handoff_placeholder` is a stub boundary ready for Voice V0.2 (VAD + local STT).
