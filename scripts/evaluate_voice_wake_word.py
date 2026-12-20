"""Empirical Wake Word Detection & Negative-Audio Evaluation Harness (Voice V0.1 Section 10).

Evaluates the active local openWakeWord ONNX CPU model (placeholder/test ``hey_jarvis_v0.1.onnx``
or a validated custom model) across:
- Positive speaking variations: normal, quiet (-12 dB), fast, slow, far-distance reverb,
  Indonesian phonetic variation, Indonesian-English mixed speech, and speech+music/rain SNR mixes.
- Negative audio: Wikimedia Commons real Indonesian speech, English speech, piano music,
  heavy rain, keyboard typing, dog barking, conversations mentioning "Cassandra" without
  addressing the assistant, near-confusable phrases, and multi-minute simulated YouTube/music
  playback streams.
- Threshold sweep (0.35, 0.50, 0.65, 0.80) reporting True Detections, False Rejections,
  False Activations, Detection Latency, Avg 80ms Frame Inference Time, and FAH honestly.

Zero personal recordings are used; all synthetic clips are generated solely from built-in
offline Windows SAPI voices and deleted cleanly when requested.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.custom_model_pipeline import (
    evaluate_onnx_wakeword_clips,
    read_wav_as_16k_mono_int16,
)
from voice.types import FRAME_SAMPLES_16K, TARGET_SAMPLE_RATE
from voice.vad import StandaloneSileroVAD
from voice.wake_word_engine import DEFAULT_OWW_MODELS_DIR


def _gain_db(pcm: np.ndarray, db: float) -> np.ndarray:
    factor = float(10.0 ** (db / 20.0))
    scaled = np.clip(pcm.astype(np.float32) * factor, -32768.0, 32767.0)
    return scaled.astype(np.int16)


def _apply_far_reverb(pcm: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Simulate far-field room reflection + mild high-frequency roll-off + -9 dB attenuation."""
    x = pcm.astype(np.float32) / 32768.0
    # Simple multi-tap room impulse response (~90ms decay)
    ir_len = int(sr * 0.12)
    ir = np.zeros(ir_len, dtype=np.float32)
    ir[0] = 0.72
    for tap_ms, amp in ((18, 0.34), (37, 0.22), (61, 0.14), (89, 0.08)):
        idx = int(sr * tap_ms / 1000.0)
        if idx < ir_len:
            ir[idx] = amp
    wet = np.convolve(x, ir, mode="full")[: x.size]
    b, a = butter(3, 4500.0 / (sr * 0.5), btype="low")
    filtered = filtfilt(b, a, wet).astype(np.float32)
    attenuated = filtered * float(10.0 ** (-9.0 / 20.0))
    return np.clip(attenuated * 32767.0, -32768.0, 32767.0).astype(np.int16)


def _mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    sig = signal.astype(np.float32)
    if noise.size == 0:
        return signal.copy()
    reps = (sig.size // noise.size) + 2
    bg = np.tile(noise.astype(np.float32), reps)[: sig.size]
    sig_rms = float(np.sqrt(np.mean(sig**2)) + 1e-6)
    bg_rms = float(np.sqrt(np.mean(bg**2)) + 1e-6)
    target_bg_rms = sig_rms / float(10.0 ** (snr_db / 20.0))
    mixed = sig + bg * (target_bg_rms / bg_rms)
    return np.clip(mixed, -32768.0, 32767.0).astype(np.int16)


def _pad_utterance(pcm: np.ndarray, lead_s: float = 0.5, tail_s: float = 0.6) -> np.ndarray:
    lead = np.zeros(int(TARGET_SAMPLE_RATE * lead_s), dtype=np.int16)
    tail = np.zeros(int(TARGET_SAMPLE_RATE * tail_s), dtype=np.int16)
    return np.concatenate((lead, pcm, tail))


def build_evaluation_corpus(synth_dir: Path) -> list[tuple[str, str, bool, np.ndarray]]:
    """Build combined positive + negative 16 kHz mono int16 evaluation corpus."""
    clips: list[tuple[str, str, bool, np.ndarray]] = []
    real_audio_dir = PROJECT_ROOT / "experiments" / "embeddinggemma2" / "datasets" / "audio"

    real_wavs: dict[str, np.ndarray] = {}
    if real_audio_dir.exists():
        for wp in sorted(real_audio_dir.glob("*.wav")):
            pcm, _ = read_wav_as_16k_mono_int16(wp)
            real_wavs[wp.stem] = pcm

    def _load_synth(name: str) -> np.ndarray:
        p = synth_dir / f"{name}.wav"
        pcm, _ = read_wav_as_16k_mono_int16(p)
        return pcm

    # ------------------------------------------------------------------
    # POSITIVE CLIPS (16 conditions for active placeholder "Hey Jarvis")
    # ------------------------------------------------------------------
    for spk in ("david", "zira"):
        norm = _load_synth(f"pos_{spk}_normal")
        clips.append((f"pos_{spk}_normal", "normal_volume", True, _pad_utterance(norm)))
        clips.append((f"pos_{spk}_quiet_m12db", "quiet_speaking", True, _pad_utterance(_gain_db(norm, -12.0))))
        clips.append((f"pos_{spk}_fast", "fast_speaking", True, _pad_utterance(_load_synth(f"pos_{spk}_fast"))))
        clips.append((f"pos_{spk}_slow", "slow_speaking", True, _pad_utterance(_load_synth(f"pos_{spk}_slow"))))
        clips.append((f"pos_{spk}_far_reverb", "far_distance_reverb", True, _pad_utterance(_apply_far_reverb(norm))))
        clips.append(
            (f"pos_{spk}_indo_phonetic", "indonesian_pronunciation", True, _pad_utterance(_load_synth(f"pos_{spk}_indo")))
        )
        clips.append(
            (f"pos_{spk}_mixed_id_en", "indonesian_english_mixed", True, _pad_utterance(_load_synth(f"pos_{spk}_mixed")))
        )

    if "aud_piano_music" in real_wavs:
        clips.append(
            (
                "pos_david_bg_music_10db",
                "wake_with_bg_music",
                True,
                _pad_utterance(_mix_at_snr(_load_synth("pos_david_normal"), real_wavs["aud_piano_music"], 10.0)),
            )
        )
        clips.append(
            (
                "pos_david_bg_music_5db",
                "wake_with_bg_music_hard",
                True,
                _pad_utterance(_mix_at_snr(_load_synth("pos_david_normal"), real_wavs["aud_piano_music"], 5.0)),
            )
        )
    if "aud_heavy_rain" in real_wavs:
        clips.append(
            (
                "pos_zira_bg_rain_10db",
                "wake_with_bg_noise",
                True,
                _pad_utterance(_mix_at_snr(_load_synth("pos_zira_normal"), real_wavs["aud_heavy_rain"], 10.0)),
            )
        )
        clips.append(
            (
                "pos_zira_bg_rain_5db",
                "wake_with_bg_noise_hard",
                True,
                _pad_utterance(_mix_at_snr(_load_synth("pos_zira_normal"), real_wavs["aud_heavy_rain"], 5.0)),
            )
        )
    # Extra challenging whisper/very-quiet (-18 dB) positives to expose over-aggressive VAD rejection
    for spk in ("david", "zira"):
        norm = _load_synth(f"pos_{spk}_normal")
        clips.append((f"pos_{spk}_very_quiet_m18db", "very_quiet_speaking", True, _pad_utterance(_gain_db(norm, -18.0))))

    # ------------------------------------------------------------------
    # NEGATIVE CLIPS (Real Wikimedia CC audio + Cassandra mentions + confusables + playback streams)
    # ------------------------------------------------------------------
    for stem, pcm in real_wavs.items():
        clips.append((f"neg_real_{stem}", f"real_{stem}", False, pcm))

    # Synthesized negative speech clips (Cassandra mentions, confusables, general Indonesian/English)
    for wp in sorted(synth_dir.glob("neg_*.wav")):
        pcm, _ = read_wav_as_16k_mono_int16(wp)
        cat = (
            "cassandra_mention_not_addressing"
            if "cassandra" in wp.stem
            else ("near_confusable_phrase" if "confusable" in wp.stem else "negative_speech")
        )
        clips.append((wp.stem, cat, False, _pad_utterance(pcm, 0.3, 0.3)))

    # Extended continuous negative playback simulation (YouTube/music/ambient/conversation ~5 minutes)
    stream_segments: list[np.ndarray] = []
    silence_gap = np.zeros(int(TARGET_SAMPLE_RATE * 0.4), dtype=np.int16)
    neg_synth_pcms = [read_wav_as_16k_mono_int16(wp)[0] for wp in sorted(synth_dir.glob("neg_*.wav"))]
    bg_music = real_wavs.get("aud_piano_music", np.zeros(TARGET_SAMPLE_RATE * 4, dtype=np.int16))
    bg_rain = real_wavs.get("aud_heavy_rain", np.zeros(TARGET_SAMPLE_RATE * 4, dtype=np.int16))
    bg_keys = real_wavs.get("aud_keyboard_typing", np.zeros(TARGET_SAMPLE_RATE * 4, dtype=np.int16))
    real_id = real_wavs.get("aud_indonesian_speech", np.zeros(TARGET_SAMPLE_RATE * 2, dtype=np.int16))
    real_en = real_wavs.get("aud_english_speech", np.zeros(TARGET_SAMPLE_RATE * 4, dtype=np.int16))

    # Build 3 distinct 100-second negative streams (~300s = 5.0 min total negative audio!)
    for idx_stream, (name, bg_bed, snr) in enumerate(
        [
            ("neg_stream_youtube_speech_music_100s", bg_music, 6.0),
            ("neg_stream_office_conversation_typing_100s", bg_keys, 8.0),
            ("neg_stream_ambient_rain_indo_en_100s", bg_rain, 5.0),
        ]
    ):
        parts: list[np.ndarray] = []
        total_samples = 0
        target_samples = TARGET_SAMPLE_RATE * 100
        i = idx_stream
        pool = [real_id, real_en, *neg_synth_pcms]
        while total_samples < target_samples and pool:
            seg = pool[i % len(pool)]
            mixed = _mix_at_snr(seg, bg_bed, snr)
            parts.append(mixed)
            parts.append(silence_gap)
            total_samples += mixed.size + silence_gap.size
            i += 1
        stream_pcm = np.concatenate(parts)[:target_samples]
        clips.append((name, "continuous_negative_playback", False, stream_pcm))

    return clips


def evaluate_standalone_vad_on_real_audio() -> list[dict[str, Any]]:
    """Verify openwakeword.vad.VAD standalone capability on actual Wikimedia Commons recordings."""
    real_audio_dir = PROJECT_ROOT / "experiments" / "embeddinggemma2" / "datasets" / "audio"
    vad = StandaloneSileroVAD(models_dir=DEFAULT_OWW_MODELS_DIR, n_threads=1)
    provider = vad.load()
    rows: list[dict[str, Any]] = []
    try:
        for wp in sorted(real_audio_dir.glob("*.wav")):
            vad.reset()
            pcm, dur = read_wav_as_16k_mono_int16(wp)
            scores: list[float] = []
            infers: list[float] = []
            offset = 0
            while offset + FRAME_SAMPLES_16K <= pcm.size:
                sc, ms = vad.score_frame(pcm[offset : offset + FRAME_SAMPLES_16K], frame_size=640)
                scores.append(sc)
                infers.append(ms)
                offset += FRAME_SAMPLES_16K
            rows.append(
                {
                    "clip_name": wp.stem,
                    "duration_seconds": round(dur, 3),
                    "execution_provider": provider,
                    "frames": len(scores),
                    "mean_vad_score": round(float(np.mean(scores)), 4) if scores else 0.0,
                    "max_vad_score": round(float(np.max(scores)), 4) if scores else 0.0,
                    "pct_frames_ge_0_30": round(100.0 * sum(1 for s in scores if s >= 0.30) / max(1, len(scores)), 1),
                    "pct_frames_ge_0_50": round(100.0 * sum(1 for s in scores if s >= 0.50) / max(1, len(scores)), 1),
                    "avg_vad_infer_ms": round(float(np.mean(infers)), 3) if infers else 0.0,
                }
            )
    finally:
        vad.unload()
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate openWakeWord ONNX CPU detection quality & integrated Silero VAD")
    ap.add_argument("--synth-dir", required=True, help="Directory with generated SAPI WAV clips")
    ap.add_argument("--out-json", required=True, help="Output JSON report path")
    ap.add_argument("--model-id", default="hey_jarvis_v0.1")
    ap.add_argument("--vad-sweep", action="store_true", help="Run VAD disabled vs enabled threshold sweep")
    args = ap.parse_args(argv)

    corpus = build_evaluation_corpus(Path(args.synth_dir))
    payload: dict[str, Any] = {
        "model_id": args.model_id,
        "is_placeholder_model": True,
        "active_phrase": "Hey Jarvis",
        "target_phrase": "Hey Cassandra",
    }

    if args.vad_sweep:
        vad_sweep: dict[str, Any] = {}
        for vad_thr in (0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80):
            res = evaluate_onnx_wakeword_clips(
                corpus,
                model_id=args.model_id,
                models_dir=DEFAULT_OWW_MODELS_DIR,
                threshold=0.50,
                vad_threshold=vad_thr,
                patience_frames=2,
                cooldown_seconds=2.0,
            )
            vad_sweep[f"{vad_thr:.2f}"] = res.to_dict()
            rejected = [c.clip_name for c in res.per_clip if c.expected_positive and not c.detected]
            false_pos = [f"{c.clip_name}({c.trigger_count})" for c in res.per_clip if (not c.expected_positive) and c.detected]
            print(
                f"[wake=0.50 vad={vad_thr:.2f}] TPR={res.true_detections}/{res.positive_clips} ({res.true_positive_rate*100:.1f}%) "
                f"| FR={res.false_rejections} {rejected} | FA={res.false_activations} {false_pos} "
                f"| det_lat={res.avg_detection_latency_ms}ms | total_infer={res.avg_frame_infer_ms:.2f}ms "
                f"| vad_infer={res.avg_vad_infer_ms:.2f}ms",
                flush=True,
            )
        standalone_rows = evaluate_standalone_vad_on_real_audio()
        print("STANDALONE_VAD_REAL_AUDIO:", json.dumps(standalone_rows, ensure_ascii=False), flush=True)
        payload["wake_threshold"] = 0.50
        payload["vad_sweep"] = vad_sweep
        payload["standalone_vad_real_audio"] = standalone_rows
    else:
        sweep: dict[str, Any] = {}
        for thr in (0.35, 0.50, 0.65, 0.80):
            res = evaluate_onnx_wakeword_clips(
                corpus,
                model_id=args.model_id,
                models_dir=DEFAULT_OWW_MODELS_DIR,
                threshold=thr,
                vad_threshold=0.0,
                patience_frames=2,
                cooldown_seconds=2.0,
            )
            sweep[f"{thr:.2f}"] = res.to_dict()
            print(
                f"[thr={thr:.2f}] TPR={res.true_detections}/{res.positive_clips} ({res.true_positive_rate*100:.1f}%) "
                f"| FR={res.false_rejections} | FA={res.false_activations} "
                f"| neg_dur={res.negative_duration_seconds:.1f}s | FAH={res.false_activations_per_hour} "
                f"| det_lat={res.avg_detection_latency_ms}ms | infer={res.avg_frame_infer_ms:.2f}ms",
                flush=True,
            )
        payload["sweep"] = sweep

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
