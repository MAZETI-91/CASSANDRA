# CASSANDRA — Custom Local Wake Word Training & Certification Report (`Hey Cassandra`)

**Date:** 2026-12-20  
**Branch:** `feature/voice`  
**Owner:** Aris (`aris_owner`, explicit opt-in consent recorded)  
**Target Phrase:** `"Hey Cassandra"`  
**Personalization Scope:** Owner-personalized personal AI companion (optimized strictly for Aris's voice)  
**Artifact:** `models/voice/custom/hey_cassandra_v0.1.onnx` (`415,929` bytes, SHA-256: `0a0e080ffa23283cee781f81e748bdd32e7858cc89227bf02a7133aeddbcb6ee`)  
**Manifest:** `models/voice/custom/hey_cassandra_v0.1.manifest.json` (`validation_passed: true`, `active_phrase: "Hey Cassandra"`)

---

## 1. Privacy, Consent & Production Safety Guarantees

- **Explicit Owner Consent:** Recorded in gitignored `data/voice_training/hey_cassandra/consent_registry.json` for speaker `aris_owner` (`accent_tag: id-ID`), sourcing 10 local recordings from `asset/wakeword_train/cassandra_wakeword_1..10.m4a`.
- **Zero Git Data Leaks:** `asset/wakeword_train/`, `data/voice_training/`, and `models/voice/` are strictly excluded in `.gitignore`. No raw audio or personal voice weights are committed to Git.
- **100% Local & CPU-Only ONNX:** Training, feature extraction, and runtime inference run strictly on local CPU (`CPUExecutionProvider`, `0 MiB` VRAM delta).
- **Zero Extra VAD Dependencies:** Reuses openWakeWord's bundled `silero_vad.onnx` (`CPUExecutionProvider`).
- **Non-Authentication Invariant:** Wake Word detection only activates voice interaction (`grants_identity_or_auth: false`); it never grants owner authentication or bypasses speaker identity checks.
- **Production LLM & Memory Untouched:** `configs/runtime_profiles.json` (`gemma4-e4b-q4-k-m-text-fullvram` D3) and `data/cassandra.db` remain unmodified. Wake Word remains **default OFF** (`enabled: false`) in `configs/app_config.json` until toggled by the owner.

---

## 2. Dataset Design & Anti-Leakage Split

All real owner recordings were decoded via PyAV (`av`) and resampled to `16 kHz mono int16` WAVs (`voice.audio_capture.resample_to_16k_mono_int16`), then split **before any augmentation**:

| Partition | Source | Count | Purpose |
|---|---|---:|---|
| Real Owner Train | `cassandra_wakeword_1..7.wav` | 7 base clips (raw + 125 augs/clip → `4,410` streaming windows) | Positive training (gain `-14..+12 dB`, speed `0.88–1.15x`, room reverb `RT60 0.08–0.34s`, mic EQ, `4.5–26 dB` real noise, preceding speech) |
| Real Owner Held-Out Test | `cassandra_wakeword_8..10.wav` | 3 untouched base clips → **30 test clips** (10 conditions each) | Strictly unseen positive evaluation (zero overlap with training) |
| Audio-Spliced Owner Counterfactuals | Train clips `#1..#7` ONLY | `3,472` windows | Removes `"Hey"` (`"Cassandra"` alone / `"<word> Cassandra"`) and truncates `"-dra"` (`"Hey Cassan..."`) in Aris's exact voice |
| Counterfactual Phrases (Train Only) | Offline Windows SAPI (`David` + `Zira`) | `318` base clips (`<other_word> Cassandra`, `Hey <close_word>`) | Forces strict temporal conjunction (`"Hey"` followed immediately by `"Cassandra"`) |
| Mentions & Confusable Speech | Offline Windows SAPI (`negatives_cassandra_mentions`, `negatives_speech`) | `60` train / `30` unseen eval mentions; `120` train / `60` unseen eval speech | Phrase-disjoint split (`m02/m05/m08/m11/m14` and `hn02/hn04/hn07/hn09/hn12/sp03/06/09/12/15` held out) |
| Real Background & Speech | Wikimedia Commons (`dog`, `en_speech`, `id_speech`, `rain`, `typing`, `piano`) | 6 real WAVs + multi-track continuous streams | Train: 45 continuous 20s multi-track streams (`900 s`); Eval: unseen mixes + independent seed streams |
| Room Tone, Silence & Clicks | Train clips `#1..#7` pre/post silence + colored noise + clicks | Train + `600 s` eval | Prevents false triggering on owner's laptop mic floor or keyboard taps |

---

## 3. Model Architecture & Training Progression

- **Feature Extraction:** Exact streaming `openwakeword.utils.AudioFeatures` (`melspectrogram.onnx` + `embedding_model.onnx`, 1280-sample / 80 ms frames, `CPUExecutionProvider`) to eliminate train-serve skew. Positive peak labels aligned to `[frame_end .. frame_end + 4]`, matching openWakeWord's `vad.prediction_buffer[-7:-4]` lookback window.
- **Architecture:** Bounded compact DNN exported to standard ONNX (`ir_version=8`, `opset=17`):
  - `Input [1, 16, 96]` → `Flatten(1536)` → **`LayerNormalization(1536)`** → `Linear(1536, 64)` → `LayerNormalization(64)` → `ReLU` → `Linear(64, 32)` → `LayerNormalization(32)` → `ReLU` → `Linear(32, 1)` → `Sigmoid` → `Output [1, 1]`.
- **Manifold-Closing OOD Regularization:** On-the-fly temporal-reversed positives, half-spliced embeddings (`[neg_0..7 | pos_8..15]` and `[pos_0..8 | neg_9..15]`), negative affine mixup, and isotropic OOD Gaussian sampling + 2-round Hard-Negative Mining (`weight_decay = 0.075`).
- **ONNX Verification:** Loaded via `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` with `max_abs_diff = 5.39e-08` vs PyTorch; `OpenWakeWordAdapter` load time `183.3 ms`, delta RAM `+34.9 MiB`, `0 MiB` VRAM.

### Iterative Engineering Progression (Honest Audit Trail)

| Iteration | Key Change | Unseen Real Aris Recall | Overall FAH (≥ 1h Neg) | Key Finding |
|---|---|---:|---:|---|
| Run 1 | Base `128→64→1` MLP (no counterfactuals) | `24/24 (100%)` | `70.26` | Model shortcut on `"Cassandra"` without `"Hey"` |
| Run 2 | Added counterfactuals (`192→96→1`, no input LN) | `24/24 (100%)` | `39.03` | Mentions dropped `14→1/30`, but large unbounded MLP overfit OOD continuous mixes |
| Run 3 | Added **Input `LayerNorm(1536)`** + `64→32→1` + OOD closing + 45 continuous streams | `24/24 (100%) @ 0.50` (`22/24 @ 0.85`) | **`0.0000` @ 0.85** (`2.93` @ 0.50) | Eliminated OOD drift; only synthetic English SAPI robot clips missed |
| **Final (Certified)** | **Owner-personalized (`Aris` real positives only) + `patience_frames = 4`, `thr = 0.50`, `vad = 0.35`** | **`30/30 (100.0%)`** | **`0.0000` over `1.358 h`** | **Passed all gates cleanly on BOTH VAD ON (`0.35`) and VAD OFF (`0.0`)** |

---

## 4. Official Certification Metrics (`1.3581 Hours` / `4,889.3 s` Unseen Negatives)

Evaluated via `voice.custom_model_pipeline.evaluate_onnx_wakeword_clips()` with `threshold = 0.50`, `patience_frames = 4`, `cooldown_seconds = 2.0`:

| Mode | Unseen Aris TPR | False Rejections | Unseen Negative Duration | False Activations | FAH | Avg Frame Infer | Avg VAD Infer | Avg Trigger Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Silero VAD ON (`0.35`)** | **100.00% (`30/30`)** | **0** | **1.3581 h (`4,889.3 s`)** | **0** | **0.0000** | `5.237 ms` | `0.880 ms` | `86.55 ms` (+ `patience=4` ~320 ms) |
| **Silero VAD OFF (`0.00`)** | **100.00% (`30/30`)** | **0** | **1.3581 h (`4,889.3 s`)** | **0** | **0.0000** | `5.046 ms` | `0.000 ms` | `82.36 ms` |

### Category Breakdown (`vad_threshold = 0.35`, `threshold = 0.50`, `patience_frames = 4`)

| Category | Clips | Duration | Detected / Triggers | Score Range `[min, avg, max]` |
|---|---:|---:|---:|---|
| `pos_real_aris_raw` (untouched `#8, #9, #10`) | 3 | `7.6 s` | **3 / 3** | `[0.9757, 0.9783, 0.9798]` |
| `pos_real_aris_quiet` (`-10 dB`) | 3 | `7.6 s` | **3 / 3** | `[0.9744, 0.9780, 0.9800]` |
| `pos_real_aris_loud` (`+6 dB`) | 3 | `7.6 s` | **3 / 3** | `[0.9759, 0.9783, 0.9797]` |
| `pos_real_aris_reverb` (`RT60 = 0.22 s`) | 3 | `7.6 s` | **3 / 3** | `[0.9678, 0.9757, 0.9803]` |
| `pos_real_aris_far_reverb` (`RT60 = 0.30 s`) | 3 | `7.6 s` | **3 / 3** | `[0.9758, 0.9774, 0.9789]` |
| `pos_real_aris_noisy` (`10 dB` rain / typing / piano) | 9 | `22.8 s` | **9 / 9** | `[0.9621, 0.9778, 0.9808]` |
| `pos_real_aris_speed` (`0.94x` & `1.06x`) | 6 | `15.3 s` | **6 / 6** | `[0.9711, 0.9771, 0.9801]` |
| `neg_cassandra_mentions_unseen` | 30 | `119.0 s` | **0 / 30** | `[0.0000, 0.0000, 0.0000]` |
| `neg_hey_confusables_and_speech_unseen` | 60 | `369.8 s` | **0 / 60** | `[0.0000, 0.0000, 0.0000]` |
| `neg_scratch_sapi_unseen` (`Hey Jarvis`, etc.) | 24 | `103.7 s` | **0 / 24** | `[0.0000, 0.0000, 0.0000]` |
| `neg_real_wikimedia_and_mixes` | 21 | `936.9 s` | **0 / 21** | `[0.0000, 0.0001, 0.0011]` |
| `neg_augmented_long_speech_streams` (primary seed) | 26 | `1,560.0 s` | **0 / 26** | `[0.0000, 0.1340, 0.9808]` |
| `neg_ambient_silence_and_clicks` | 10 | `600.0 s` | **0 / 10** | `[0.0000, 0.0000, 0.0000]` |
| `neg_independent_seed_speech` (fresh seed `99999`) | 14 | `840.0 s` | **0 / 14** | `[0.0000, 0.0323, 0.2419]` |
| `neg_independent_seed_bg` (fresh seed `99999`) | 6 | `360.0 s` | **0 / 6** | `[0.0000, 0.0057, 0.0332]` |

---

## 5. Honest Scope & Limitations Disclosure

1. **Single-Speaker Personalization:** Trained specifically on Aris's 10 recordings (7 train / 3 held-out test). Other speakers (e.g., guests or synthetic voices) are intentionally not expected to trigger this model reliably; if multi-speaker wake word is ever desired later, additional consented recordings from those speakers can be added and retrained via `scripts/train_custom_hey_cassandra.py`.
2. **Offline Negative Benchmark Composition:** The `1.3581 hours` negative benchmark combines unseen held-out synthetic speech/hard-negatives (`36.9 min`), real Wikimedia speech/music/rain/typing/dog mixes (`21.6 min`), and ambient room/click noise (`10.0 min`). Live multi-day soak testing with Aris's real laptop microphone and everyday background media (YouTube/music/calls) remains the definitive real-world check; Aris can fine-tune `threshold` (`0.40–0.75`) directly in Settings if needed.
3. **Runtime Activation:** Configured in `configs/app_config.json` (`model_id: "hey_cassandra_v0.1"`, `threshold: 0.5`, `vad_threshold: 0.35`, `patience_frames: 4`, `cooldown_seconds: 2.0`, `enabled: false`).

---

## 6. Reproducible Artifacts & Scripts

- Trainer: `scripts/train_custom_hey_cassandra.py`
- Certifier: `scripts/certify_hey_cassandra.py`
- Active Model (gitignored): `models/voice/custom/hey_cassandra_v0.1.onnx`
- Certified Manifest (gitignored): `models/voice/custom/hey_cassandra_v0.1.manifest.json`
- Raw Certification JSON (gitignored): `data/voice_training/hey_cassandra/exports/hey_cassandra_v0.1_certification.json`
