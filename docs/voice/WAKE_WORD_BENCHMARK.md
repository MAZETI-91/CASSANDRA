# CASSANDRA Voice V0.1 — Wake Word Detection & Coexistence Benchmark

**Milestone:** `VOICE V0.1 — OPENWAKEWORD INTEGRATION`  
**Branch:** `feature/voice`  
**Evaluated Active Model:** `hey_jarvis_v0.1.onnx` (**Placeholder / Test Model**; active phrase `"Hey Jarvis"`, target phrase `"Hey Cassandra"` NOT yet trained)  
**Execution Provider:** `onnxruntime==1.32.0` (`CPUExecutionProvider`, `ncpu=1`, **0 CUDA / 0 VRAM**)  
**Hardware:** Intel 14-core / 20-thread CPU, 12 GB RAM (`11.71 GiB` usable), NVIDIA RTX 3050 Laptop 6 GB VRAM, Windows 11 x64  

> [!IMPORTANT]
> **Strict Honesty Disclosure:**
> 1. All detection metrics below measure the pre-trained placeholder model `hey_jarvis_v0.1.onnx` (`"Hey Jarvis"`). **CASSANDRA does NOT yet support `"Hey Cassandra"`** until a custom ONNX model trained on synthetic + explicitly consented real recordings passes acceptance testing.
> 2. Total negative audio evaluated is **434.73 seconds (7.25 minutes)** across 25 clips. Because this is `< 1.0 hour`, **no claim of low production False Activations per Hour (FAH) is made** in this report.

---

## 1. Test Methodology & Corpus

Evaluation script: [`scripts/evaluate_voice_wake_word.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/scripts/evaluate_voice_wake_word.py) driving [`voice/custom_model_pipeline.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/custom_model_pipeline.py) (`evaluate_onnx_wakeword_clips`) through the production `OpenWakeWordAdapter` (`CPUExecutionProvider`, `patience_frames=2`, `cooldown_seconds=2.0`, 16 kHz mono int16 explicit resampling).

### Positive Set (16 clips, 2 offline Windows SAPI speakers: David & Zira)
- Normal volume (`pos_david_normal`, `pos_zira_normal`)
- Quiet speaking `-12 dB` (`pos_david_quiet_m12db`, `pos_zira_quiet_m12db`)
- Fast speaking (`pos_david_fast`, `pos_zira_fast`)
- Slow speaking (`pos_david_slow`, `pos_zira_slow`)
- Far distance + simulated room reverb (`pos_david_far_reverb`, `pos_zira_far_reverb`)
- Indonesian phonetic pronunciation (`pos_david_indo_phonetic`, `pos_zira_indo_phonetic`)
- Indonesian-English mixed speech containing wake phrase (`pos_david_mixed_id_en`, `pos_zira_mixed_id_en`)
- Wake phrase mixed with real background piano music at `10 dB SNR` (`pos_david_bg_music_10db`)
- Wake phrase mixed with real heavy rain noise at `10 dB SNR` (`pos_zira_bg_rain_10db`)

### Negative Set (25 clips, total duration `434.73 s` / `7.25 min`)
- **6 Real Wikimedia Commons Audio Clips** (from `experiments/embeddinggemma2/datasets/audio/`): dog barking (`2.61 s`), English speech (`8.00 s`), heavy rain (`8.00 s`), Indonesian speech (`2.26 s`), keyboard typing (`8.00 s`), piano music (`8.00 s`).
- **6 "Cassandra" Mentions Without Addressing** (`neg_*_cassandra_mention_en`, `neg_*_cassandra_mention_id`, `neg_*_cassandra_phrase_vs_placeholder`): confirms mentioning `"Cassandra"` or `"Hey Cassandra"` does not trigger the placeholder model.
- **6 Near-Confusable Phrases** (`neg_*_confusable_en`, `neg_*_confusable_id`, `neg_*_confusable_service`).
- **4 General Negative Speech Clips** (`neg_*_general_id`, `neg_*_general_tech`).
- **3 Continuous Layered Negative Playback Streams (`3 × 100.0 s = 300.0 s`):**
  1. `neg_stream_youtube_speech_music_100s` (speech + real piano music loop)
  2. `neg_stream_office_conversation_typing_100s` (speech + real keyboard typing loop)
  3. `neg_stream_ambient_rain_indo_en_100s` (Indonesian/English negative speech + real heavy rain loop)

---

## 2. Threshold Sweep Summary (`patience_frames = 2`, `cooldown = 2.0 s`)

| Threshold | Positive Detections (TPR) | False Rejections | Isolated Negative FA (22 clips / 134.7 s) | Continuous Stream FA (3 clips / 300.0 s) | Total FA (434.73 s) | Extrapolated FAH *(Non-Statistically-Sufficient <1h)* | Avg Detection Latency | Avg 80 ms Frame Infer |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.35** | 16 / 16 (100.0%) | 0 | 0 | 3 | **3** | 24.84 / hr *(7.25 min)* | 90.59 ms | 13.071 ms |
| **0.50 (Default)** | 16 / 16 (100.0%) | 0 | 0 | 2 | **2** | 16.56 / hr *(7.25 min)* | 90.32 ms | 13.042 ms |
| **0.65** | 16 / 16 (100.0%) | 0 | 0 | 2 | **2** | 16.56 / hr *(7.25 min)* | 90.39 ms | 12.987 ms |
| **0.80** | 16 / 16 (100.0%) | 0 | 0 | 2 | **2** | 16.56 / hr *(7.25 min)* | 90.36 ms | 13.237 ms |

> [!NOTE]
> Detection latency is measured as `80.0 ms` (frame accumulation window) + ONNX inference time on the triggering frame (`~10.3 ms` under offline sweep; `~6.36 ms` steady-state in live coexistence).

---

## 3. Per-Condition Breakdown (Default Threshold `0.50`)

### Positive Conditions (`16 / 16` Detected)

| Condition | Speaker | Detected | Max Score | Triggers | Detection Latency (ms) |
|---|---|---|---:|---:|---:|
| Normal volume | David / Zira | YES / YES | 0.9932 / 0.9898 | 1 / 1 | 90.65 / 90.02 |
| Quiet speaking (`-12 dB`) | David / Zira | YES / YES | 0.9931 / 0.9916 | 1 / 1 | 90.18 / 91.03 |
| Fast speaking | David / Zira | YES / YES | 0.9974 / 0.9988 | 1 / 1 | 90.30 / 89.83 |
| Slow speaking | David / Zira | YES / YES | 0.9878 / 0.9947 | 1 / 1 | 91.31 / 90.01 |
| Far distance + room reverb | David / Zira | YES / YES | 0.9828 / 0.9221 | 1 / 1 | 91.22 / 90.36 |
| Indonesian phonetic pronunciation | David / Zira | YES / YES | 0.8501 / 0.9783 | 1 / 1 | 89.86 / 90.11 |
| Indonesian-English mixed speech | David / Zira | YES / YES | 0.9912 / 0.9862 | 1 / 1 | 89.68 / 90.05 |
| Wake + background piano (`10 dB SNR`) | David | YES | 0.9933 | 1 | 90.84 |
| Wake + background rain (`10 dB SNR`) | Zira | YES | 0.9914 | 1 | 89.63 |

### Negative Conditions (`25` clips, `434.73 s`)

| Negative Category | Clips | Duration (s) | Max Score Seen | False Activations (`thr=0.50`) | Observation |
|---|---:|---:|---:|---:|---|
| Real Wikimedia Commons audio (rain, piano, typing, bark, EN/ID speech) | 6 | 36.87 | `0.0208` | **0** | Clean rejection across all real environmental & speech audio. |
| `"Cassandra"` mentions (EN/ID & `"Hey Cassandra"` vs placeholder) | 6 | 35.34 | `0.0003` | **0** | Zero leakage from target phrase into placeholder model. |
| Near-confusable phrases (EN/ID) | 6 | 32.07 | `0.0202` | **0** | Clean rejection of phonetically close utterances. |
| Isolated general negative speech (EN/ID) | 4 | 30.45 | `0.4095` | **0** | `neg_zira_general_id` peaked at `0.4095` (justifies default `thr=0.50` over `0.35`). |
| Continuous ambient rain + Indo/EN speech stream | 1 | 100.00 | `0.2986` | **0** | Zero false activations across 100 s. |
| Continuous YouTube-style speech + piano stream | 1 | 100.00 | `0.9916` | **1** | **False activation observed** (see analysis below). |
| Continuous office conversation + typing stream | 1 | 100.00 | `0.8160` | **1** | **False activation observed** (see analysis below). |

### Honest Analysis of the 2 False Activations
In both continuous layered negative streams, English-trained Windows SAPI Zira read Indonesian sentences containing syllables like *"belajar"* / *"jari-jariku"* blended with rhythmic background piano/typing; the English-only pre-trained `hey_jarvis_v0.1.onnx` classifier scored `0.816–0.992` on that synthetic phonetic artifact, triggering once per 100 s stream even at `thr = 0.80`.

**Engineering takeaway:**
1. Pre-trained English placeholder models exhibit out-of-domain false-positive pockets on Indonesian syllables under background noise.
2. Keeping default `threshold = 0.50` eliminates isolated borderline spikes (`0.4095`), and users can raise the slider up to `0.90` in Settings.
3. Training the future custom `"Hey Cassandra"` model **must include extensive real Indonesian & mixed Indonesian-English negative speech + music/YouTube background clips** and pass `>= 1.0 hour` real negative evaluation (`FAH <= 0.50`) before promotion.

---

## 4. Built-in Silero VAD Benchmark: Disabled (`0.00`) vs. Enabled (`0.15–0.80`)

Per the Built-in VAD Task Amendment, CASSANDRA reuses `openWakeWord`'s integrated Silero VAD (`openwakeword.model.Model(vad_threshold=...)`, `silero_vad.onnx`, `CPUExecutionProvider` — zero external VAD dependencies). Rather than assuming `0.50` is optimal, we swept `vad_threshold` across `0.00` (OFF) through `0.80` at `wake_threshold = 0.50` on an expanded corpus of **20 positive clips** (original 16 + `-18 dB` very quiet + `5 dB SNR` hard rain/piano) plus **8 extreme stress positive clips** (`-24 dB`, `-30 dB`, `-15 dB` far reverb, `0 dB` & `-3 dB SNR` heavy rain/piano) and **25 negative clips (`434.73 s`)**.

### A. VAD Threshold Sweep (`wake_threshold = 0.50`, `patience = 2`, `cooldown = 2.0 s`)

| `vad_threshold` | Standard Positive TPR (`20` clips) | Extreme Stress Positive TPR (`8` clips) | False Rejections | Real Heavy Rain Max Wake Score | Real Piano Music Max Wake Score | Total Negative FA (`434.73 s`) | Avg Detection Latency | Avg Total 80 ms Infer | Avg Silero VAD Infer |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.00` (VAD OFF)** | 20 / 20 (100.0%) | 8 / 8 (100.0%) | 0 | `0.0143` | `0.0208` | 2 *(speech streams)* | 81.95 ms | 2.51 ms | 0.00 ms |
| **`0.15`** | 20 / 20 (100.0%) | — | 0 | `0.0004` (-97.2%) | `0.0208` | 2 *(speech streams)* | 82.46 ms | 3.21 ms | 0.58 ms |
| **`0.25`** | 20 / 20 (100.0%) | 8 / 8 (100.0%) *(at 0.20–0.30)* | 0 | `0.0001` (-99.3%) | `0.0002` (-99.0%) | 2 *(speech streams)* | 82.54 ms | 3.23 ms | 0.59 ms |
| **`0.35` (Selected Default)** | **20 / 20 (100.0%)** | **8 / 8 (100.0%)** | **0** | **`0.0000` (-100%)** | **`0.0002` (-99.0%)** | 2 *(speech streams)* | **82.52 ms** | **3.19 ms** | **0.58 ms** |
| **`0.50`** | 20 / 20 (100.0%) | 8 / 8 (100.0%) | 0 | `0.0000` (-100%) | `0.0002` (-99.0%) | 2 *(speech streams)* | 82.46 ms | 3.31 ms | 0.59 ms |
| **`0.65`** | 20 / 20 (100.0%) | 8 / 8 (100.0%) | 0 | `0.0000` (-100%) | `0.0002` (-99.0%) | 2 *(speech streams)* | 82.50 ms | 3.19 ms | 0.58 ms |
| **`0.80`** | 20 / 20 (100.0%) | 8 / 8 (100.0%) | 0 | `0.0000` (-100%) | `0.0002` (-99.0%) | 2 *(speech streams)* | 82.44 ms | 3.16 ms | 0.57 ms |

### B. Standalone `openwakeword.vad.VAD` Evaluation on Real Wikimedia Audio (`CPUExecutionProvider`)

Preserved via [`voice/vad.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/voice/vad.py) (`StandaloneSileroVAD`) for future speech tracking & endpointing:

| Real Wikimedia Recording | Duration (s) | Mean VAD Score | Max VAD Score | Frames `>= 0.30` | Frames `>= 0.50` | Avg VAD Frame Infer |
|---|---:|---:|---:|---:|---:|---:|
| `aud_english_speech` (real human speech) | 8.00 | `0.8703` | `0.9999` | **90.0%** | 89.0% | `0.515 ms` |
| `aud_indonesian_speech` (real human speech) | 2.26 | `0.8064` | `0.9995` | **85.7%** | 78.6% | `0.561 ms` |
| `aud_keyboard_typing` (non-speech) | 8.00 | `0.0134` | `0.0299` | **0.0%** | 0.0% | `0.473 ms` |
| `aud_heavy_rain` (non-speech) | 8.00 | `0.0600` | `0.4536` | 3.0% | 0.0% | `0.473 ms` |
| `aud_dog_barking` (non-speech) | 2.61 | `0.1510` | `0.8827` | 12.5% | 9.4% | `0.491 ms` |
| `aud_piano_music` (non-speech) | 8.00 | `0.2994` | `0.9776` | 25.0% | 18.0% | `0.474 ms` |

### C. Empirical Threshold Selection Rationale (Why `0.35`, Not Blindly `0.50`)
1. **Non-speech suppression saturates by `0.35`:** At `vad_threshold = 0.35`, `neg_real_aud_heavy_rain` wake score drops from `0.0143` to **`0.0000`** (`100%` suppressed), `neg_real_aud_piano_music` drops from `0.0208` to **`0.0002`** (`-99.0%`), and `neg_real_aud_keyboard_typing` remains **`0.0000`**—matching `0.50`, `0.65`, and `0.80`.
2. **Higher safety margin on real Indonesian speech:** On real Indonesian speech (`aud_indonesian_speech.wav`), **`85.7%`** of frames pass `>= 0.30` compared to **`78.6%`** at `>= 0.50` (`+7.1%` more speech frames retained, reducing false-rejection risk for softer Indonesian syllables).
3. **Minimal compute cost:** Integrated Silero VAD adds only **`+0.58 ms`** per 80 ms frame (`2.51 ms → 3.19 ms`) on `CPUExecutionProvider` (`0.0 MiB` VRAM).
4. **Honest boundary:** The 2 false activations in the 100 s speech+music/typing streams occurred **during spoken speech** (where Silero VAD legitimately scored speech `> 0.85`), proving that VAD filters **non-speech noise**, while speech-to-speech false positives must be solved by training the custom `"Hey Cassandra"` classifier with Indonesian negative speech.

---

## 5. Live Full-Stack Coexistence Benchmark (With Integrated Silero VAD Active)

Benchmark script: [`scripts/benchmark_voice_coexistence.py`](file:///D:/Experiment%20Area/Project/CASSANDRA/scripts/benchmark_voice_coexistence.py).  
Runs **live Windows microphone capture (`sounddevice`) + `openWakeWord` + integrated Silero VAD (`vad_threshold = 0.35`, ONNX CPU)** concurrently with:
- `CassandraCoreRuntime` (Tauri Local API Server)
- `Gemma 4 E4B Q4_K_M — Full VRAM Text` (real `llama-server.exe` CUDA inference)
- `EmbeddingGemma-300M Q8_0` CPU server (real document ingestion & knowledge search)
- Isolated temporary SQLite DB (`data/cassandra.db` strictly untouched and verified by SHA-256 + `PRAGMA integrity_check`).

| Metric | Baseline (Gemma D3 Active, Wake Word OFF) | Wake Word + Silero VAD Active (`STANDBY`, 10 s Live Mic) | Concurrent Full Stack (Wake Word + VAD + EmbeddingGemma + Gemma D3) |
|---|---:|---:|---:|
| Wake Word State | `DISABLED` | `STANDBY` | `STANDBY` (`still_standby = true`) |
| Microphone Active | `false` | `true` (`Microsoft Sound Mapper - Input`) | `true` |
| ONNX Execution Providers (Wake + VAD) | — | `CPUExecutionProvider` + `CPUExecutionProvider` | `CPUExecutionProvider` + `CPUExecutionProvider` |
| Integrated Silero VAD Setting | — | `vad_enabled = true`, `vad_threshold = 0.35` | `vad_enabled = true`, `vad_threshold = 0.35` |
| Dedicated GPU VRAM | `4,959.0 MiB` (`4,989.0` pre-wake) | `4,989.0 MiB` (**`+0.0 MiB` delta**) | `4,989.0 MiB` (**`+0.0 MiB` delta**) |
| Python Core Process RSS | `177.99 MiB` (`180.47` pre-wake) | `297.59 MiB` (`+117.12 MiB` total; ONNX+VAD `+46.55 MiB`) | Stable (`2,348.07 MiB` system RAM free) |
| System Available RAM | `2,854.09 MiB` | `2,398.12 MiB` | `2,348.07 MiB` (after EmbeddingGemma CPU boot) |
| Normalized Process CPU (`20` threads) | `0.00%` | **`0.40%`** (`+0.04%` vs VAD OFF) | Uninterrupted |
| Frames Processed / Dropped / Overflow | `0 / 0 / 0` | `121 / 0 / 0` (10 s) | **`173 / 0 / 0`** |
| Avg 80 ms Frame Inference (Total / VAD) | — | **`7.494 ms` / `1.279 ms`** (9.4% of 80 ms frame budget) | Stable |
| Avg Capture Queue Latency | — | **`0.360 ms`** | Stable |
| Pre-Roll Ring Buffer Size | `0 B` | **`32,000 B`** (`31.25 KiB`, fixed 1.0 s) | Fixed `32,000 B` |
| EmbeddingGemma-300M Ingest & Search | — | — | `status = indexed` (`1,687.63 ms`), `hits = 1` |
| Gemma 4 E4B Response Accuracy | PASS (`Muhamad Aris Setiawan` + `UDINUS`) | — | PASS (`Muhamad Aris Setiawan` + `UDINUS`) |
| Gemma 4 E4B Generation Speed | `40.84 tok/s` (`2,454.01 ms`) | — | **`40.78 tok/s`** (`2,138.58 ms`, `-0.15%`) |
| Post-Shutdown Orphan `llama-server.exe` | — | — | **`0`** |
| Production `data/cassandra.db` Integrity | SHA-256 `cffe3173...` | Untouched | **Identical SHA-256 + `PRAGMA integrity_check = ok`** |

### Coexistence Verdict
**PASS.** Running local `openWakeWord` + integrated Silero VAD (`vad_threshold = 0.35`, ONNX CPU) alongside Gemma 4 E4B Full-VRAM D3 and EmbeddingGemma-300M CPU introduces **`0.0 MiB` VRAM overhead**, **`0.40%` total CPU load**, **`1.279 ms` live Silero VAD frame time**, **`0` dropped audio frames**, and **effectively zero (`-0.15%`) impact** on Gemma chat generation speed (`40.84 → 40.78 tok/s`).
