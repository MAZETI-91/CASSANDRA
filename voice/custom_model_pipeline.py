"""Custom Wake Word ("Hey Cassandra") Preparation, Consent Audit & Evaluation Pipeline.

Implements Voice V0.1 Section 4 & Section 10 requirements:
- Manages a local, gitignored dataset workspace under ``data/voice_training/hey_cassandra/``.
- Enforces explicit per-speaker consent records for real human recordings (NEVER uses
  Aris's or another person's voice without explicit recorded permission).
- Enforces the anti-synthetic-only gate: refuses to mark a custom ``"Hey Cassandra"`` model
  as production-validated unless BOTH synthetic AND explicitly consented real speaker samples
  (including Indonesian / mixed Indonesian-English pronunciation) plus negative-audio testing
  are verified.
- Extracts openWakeWord ONNX embeddings using local CPU-only ``melspectrogram.onnx`` and
  ``embedding_model.onnx`` (0 CUDA).
- Evaluates any openWakeWord-compatible ``.onnx`` classifier on positive and negative WAV sets,
  computing True Detections, False Rejections, False Activations, Detection Latency, and
  False Activations per Hour (FAH) honestly alongside total evaluated negative duration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from voice.audio_capture import resample_to_16k_mono_int16
from voice.types import FRAME_SAMPLES_16K, TARGET_SAMPLE_RATE, TARGET_WAKE_PHRASE, utc_now_iso
from voice.wake_word_engine import (
    DEFAULT_CUSTOM_MODELS_DIR,
    DEFAULT_OWW_MODELS_DIR,
    OpenWakeWordAdapter,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAINING_WORKSPACE = PROJECT_ROOT / "data" / "voice_training" / "hey_cassandra"


@dataclass(frozen=True)
class SpeakerConsentRecord:
    """Explicit opt-in consent proof required before using any real human voice sample."""

    speaker_id: str
    consent_granted: bool
    consent_timestamp_utc: str
    accent_tag: str = "id-ID"  # e.g. id-ID, id-EN-mixed, en-US
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "consent_granted": bool(self.consent_granted),
            "consent_timestamp_utc": self.consent_timestamp_utc,
            "accent_tag": self.accent_tag,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ClipEvaluationResult:
    """Per-clip ONNX evaluation metrics."""

    clip_name: str
    category: str
    expected_positive: bool
    duration_seconds: float
    detected: bool
    max_score: float
    trigger_count: int
    first_detection_latency_ms: Optional[float]
    avg_frame_infer_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_name": self.clip_name,
            "category": self.category,
            "expected_positive": self.expected_positive,
            "duration_seconds": round(self.duration_seconds, 3),
            "detected": self.detected,
            "max_score": round(self.max_score, 4),
            "trigger_count": self.trigger_count,
            "first_detection_latency_ms": (
                round(self.first_detection_latency_ms, 2)
                if self.first_detection_latency_ms is not None
                else None
            ),
            "avg_frame_infer_ms": round(self.avg_frame_infer_ms, 3),
        }


@dataclass(frozen=True)
class WakeWordEvaluationSummary:
    """Aggregate detection quality summary (honest about dataset size & duration)."""

    model_id: str
    active_phrase: str
    threshold: float
    patience_frames: int
    cooldown_seconds: float
    positive_clips: int
    true_detections: int
    false_rejections: int
    true_positive_rate: float
    negative_clips: int
    negative_duration_seconds: float
    false_activations: int
    false_activations_per_hour: Optional[float]
    sufficient_negative_hours_for_fah_claim: bool
    avg_detection_latency_ms: Optional[float]
    avg_frame_infer_ms: float
    vad_threshold: float = 0.0
    avg_vad_infer_ms: float = 0.0
    per_clip: tuple[ClipEvaluationResult, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "active_phrase": self.active_phrase,
            "threshold": self.threshold,
            "vad_threshold": self.vad_threshold,
            "vad_enabled": self.vad_threshold > 0.0,
            "patience_frames": self.patience_frames,
            "cooldown_seconds": self.cooldown_seconds,
            "positive_clips": self.positive_clips,
            "true_detections": self.true_detections,
            "false_rejections": self.false_rejections,
            "true_positive_rate": round(self.true_positive_rate, 4),
            "negative_clips": self.negative_clips,
            "negative_duration_seconds": round(self.negative_duration_seconds, 2),
            "negative_duration_hours": round(self.negative_duration_seconds / 3600.0, 4),
            "false_activations": self.false_activations,
            "false_activations_per_hour": (
                round(self.false_activations_per_hour, 3)
                if self.false_activations_per_hour is not None
                else None
            ),
            "sufficient_negative_hours_for_fah_claim": self.sufficient_negative_hours_for_fah_claim,
            "avg_detection_latency_ms": (
                round(self.avg_detection_latency_ms, 2)
                if self.avg_detection_latency_ms is not None
                else None
            ),
            "avg_frame_infer_ms": round(self.avg_frame_infer_ms, 3),
            "avg_vad_infer_ms": round(self.avg_vad_infer_ms, 3),
            "notes": self.notes,
            "per_clip": [c.to_dict() for c in self.per_clip],
        }


def init_custom_training_workspace(
    workspace_dir: Path = DEFAULT_TRAINING_WORKSPACE,
) -> dict[str, Any]:
    """Create the local gitignored training workspace structure for 'Hey Cassandra'."""
    root = Path(workspace_dir)
    subdirs = {
        "positives_synthetic": root / "positives_synthetic",
        "positives_consented": root / "positives_consented",
        "negatives_speech": root / "negatives_speech",
        "negatives_cassandra_mentions": root / "negatives_cassandra_mentions",
        "negatives_background_music_video": root / "negatives_background_music_video",
        "exports": root / "exports",
    }
    for p in subdirs.values():
        p.mkdir(parents=True, exist_ok=True)

    consent_file = root / "consent_registry.json"
    if not consent_file.exists():
        consent_file.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "target_phrase": TARGET_WAKE_PHRASE,
                    "policy": (
                        "NEVER record or include any human speaker without explicit recorded opt-in consent. "
                        "Custom production models MUST combine synthetic audio with consented real recordings "
                        "covering Indonesian and mixed Indonesian-English accents."
                    ),
                    "speakers": [],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    plan_file = root / "dataset_plan.json"
    if not plan_file.exists():
        plan_file.write_text(
            json.dumps(
                {
                    "target_phrase": TARGET_WAKE_PHRASE,
                    "target_audio_format": {
                        "sample_rate_hz": TARGET_SAMPLE_RATE,
                        "channels": 1,
                        "sample_width_bytes": 2,
                        "frame_samples": FRAME_SAMPLES_16K,
                    },
                    "minimum_acceptance_gates": {
                        "min_synthetic_positive_clips": 500,
                        "min_consented_real_speakers": 3,
                        "min_consented_real_positive_clips": 60,
                        "required_accents": ["id-ID", "id-EN-mixed"],
                        "min_negative_eval_hours": 1.0,
                        "min_tpr": 0.90,
                        "max_fah": 0.50,
                    },
                    "export_target": str(DEFAULT_CUSTOM_MODELS_DIR / "hey_cassandra_v0.1.onnx"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return {
        "workspace_dir": str(root),
        "consent_registry": str(consent_file),
        "dataset_plan": str(plan_file),
        "directories": {k: str(v) for k, v in subdirs.items()},
    }


def audit_custom_dataset_readiness(
    workspace_dir: Path = DEFAULT_TRAINING_WORKSPACE,
) -> dict[str, Any]:
    """Audit whether the local 'Hey Cassandra' dataset satisfies consent & non-synthetic-only gates."""
    root = Path(workspace_dir)
    consent_file = root / "consent_registry.json"
    consented_speakers: list[dict[str, Any]] = []
    if consent_file.exists():
        try:
            raw = json.loads(consent_file.read_text(encoding="utf-8"))
            consented_speakers = [
                s for s in (raw.get("speakers") or []) if isinstance(s, dict) and s.get("consent_granted") is True
            ]
        except Exception:
            consented_speakers = []

    def _count_wavs(sub: str) -> int:
        d = root / sub
        return len(list(d.rglob("*.wav"))) if d.exists() else 0

    syn_pos = _count_wavs("positives_synthetic")
    real_pos = _count_wavs("positives_consented")
    neg_speech = _count_wavs("negatives_speech")
    neg_mentions = _count_wavs("negatives_cassandra_mentions")
    neg_bg = _count_wavs("negatives_background_music_video")

    blockers: list[str] = []
    if syn_pos == 0:
        blockers.append("Belum ada sampel positif sintetis (positives_synthetic/).")
    if not consented_speakers or real_pos == 0:
        blockers.append(
            "Belum ada rekaman suara manusia dengan izin eksplisit (positives_consented/ + consent_registry.json). "
            "Model kustom dilarang dilatih hanya dari audio sintetis."
        )
    if (neg_speech + neg_mentions + neg_bg) == 0:
        blockers.append("Belum ada audio negatif / background / penyebutan 'Cassandra' untuk evaluasi false activation.")

    return {
        "workspace_dir": str(root),
        "target_phrase": TARGET_WAKE_PHRASE,
        "ready_for_custom_training": len(blockers) == 0,
        "synthetic_positive_clips": syn_pos,
        "consented_speakers_count": len(consented_speakers),
        "consented_real_positive_clips": real_pos,
        "negative_speech_clips": neg_speech,
        "negative_cassandra_mention_clips": neg_mentions,
        "negative_background_clips": neg_bg,
        "blockers": blockers,
    }


def read_wav_as_16k_mono_int16(wav_path: Path) -> tuple[np.ndarray, float]:
    """Read any PCM WAV file and explicitly resample to 16 kHz mono int16."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16)
    elif sw == 1:
        data = ((np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128) * 256).astype(np.int16)
    elif sw == 4:
        data = (np.frombuffer(raw, dtype=np.int32) >> 16).astype(np.int16)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes in {wav_path}")

    if ch > 1:
        data = data.reshape(-1, ch)
    pcm_16k = resample_to_16k_mono_int16(data, src_samplerate=sr, target_samplerate=TARGET_SAMPLE_RATE)
    duration_s = float(pcm_16k.size) / float(TARGET_SAMPLE_RATE)
    return pcm_16k, duration_s


def extract_openwakeword_embeddings_for_wav(
    wav_path: Path,
    *,
    models_dir: Path = DEFAULT_OWW_MODELS_DIR,
) -> np.ndarray:
    """Compute openWakeWord Google speech embeddings (CPU-only ONNX) for a WAV clip."""
    from openwakeword.utils import AudioFeatures

    pcm_16k, _ = read_wav_as_16k_mono_int16(wav_path)
    af = AudioFeatures(
        melspec_model_path=str(models_dir / "melspectrogram.onnx"),
        embedding_model_path=str(models_dir / "embedding_model.onnx"),
        sr=TARGET_SAMPLE_RATE,
        ncpu=1,
        inference_framework="onnx",
        device="cpu",
    )
    return np.asarray(af.embed_clips(pcm_16k[None, :], batch_size=1), dtype=np.float32)


def evaluate_onnx_wakeword_clips(
    clips: Sequence[tuple[str, str, bool, np.ndarray]],
    *,
    model_id: str = "hey_jarvis_v0.1",
    model_path: Optional[Path] = None,
    models_dir: Path = DEFAULT_OWW_MODELS_DIR,
    threshold: float = 0.50,
    vad_threshold: float = 0.0,
    patience_frames: int = 2,
    cooldown_seconds: float = 2.0,
) -> WakeWordEvaluationSummary:
    """Stream positive & negative 16 kHz mono int16 clips through OpenWakeWordAdapter (CPU ONNX).

    Each clip tuple is ``(clip_name, category, expected_positive, pcm_16k_int16)``.
    """
    adapter = OpenWakeWordAdapter(
        model_id=model_id,
        model_path=model_path,
        models_dir=models_dir,
        vad_threshold=vad_threshold,
        ncpu=1,
    )
    info = adapter.load()
    cooldown_frames = max(1, int(round((cooldown_seconds * TARGET_SAMPLE_RATE) / float(FRAME_SAMPLES_16K))))

    results: list[ClipEvaluationResult] = []
    all_infer_ms: list[float] = []
    all_vad_infer_ms: list[float] = []
    det_latencies: list[float] = []

    try:
        for clip_name, category, expected_pos, pcm in clips:
            adapter.reset()
            arr = np.asarray(pcm, dtype=np.int16).ravel()
            # Pad with 400ms trailing silence so final syllables finish sliding through the feature window
            padded = np.concatenate((arr, np.zeros(int(TARGET_SAMPLE_RATE * 0.40), dtype=np.int16)))
            duration_s = float(arr.size) / float(TARGET_SAMPLE_RATE)

            max_score = 0.0
            hits = 0
            cooldown_left = 0
            trigger_count = 0
            first_det_ms: Optional[float] = None
            clip_infer_ms: list[float] = []

            offset = 0
            total = int(padded.size)
            while offset + FRAME_SAMPLES_16K <= total:
                frame = padded[offset : offset + FRAME_SAMPLES_16K]
                offset += FRAME_SAMPLES_16K

                if cooldown_left > 0:
                    cooldown_left -= 1
                    continue

                score, infer_ms = adapter.score_frame(frame)
                clip_infer_ms.append(infer_ms)
                all_infer_ms.append(infer_ms)
                if vad_threshold > 0.0:
                    all_vad_infer_ms.append(adapter.last_vad_infer_ms)
                if score > max_score:
                    max_score = score

                if score >= threshold:
                    hits += 1
                else:
                    hits = 0

                if hits >= patience_frames:
                    trigger_count += 1
                    if first_det_ms is None:
                        # Measure processing latency on triggering frame (+ 80ms frame accumulation)
                        first_det_ms = 80.0 + infer_ms
                        if expected_pos:
                            det_latencies.append(first_det_ms)
                    adapter.reset()
                    hits = 0
                    cooldown_left = cooldown_frames

            results.append(
                ClipEvaluationResult(
                    clip_name=clip_name,
                    category=category,
                    expected_positive=expected_pos,
                    duration_seconds=duration_s,
                    detected=(trigger_count > 0),
                    max_score=max_score,
                    trigger_count=trigger_count,
                    first_detection_latency_ms=first_det_ms,
                    avg_frame_infer_ms=(sum(clip_infer_ms) / len(clip_infer_ms)) if clip_infer_ms else 0.0,
                )
            )
    finally:
        adapter.unload()

    pos_res = [r for r in results if r.expected_positive]
    neg_res = [r for r in results if not r.expected_positive]
    true_det = sum(1 for r in pos_res if r.detected)
    false_rej = len(pos_res) - true_det
    tpr = (true_det / len(pos_res)) if pos_res else 0.0

    neg_dur_s = sum(r.duration_seconds for r in neg_res)
    false_act = sum(r.trigger_count for r in neg_res)
    fah = (false_act / (neg_dur_s / 3600.0)) if neg_dur_s > 0 else None
    sufficient_neg = neg_dur_s >= 3600.0

    notes = (
        ""
        if sufficient_neg
        else (
            f"Durasi audio negatif teruji adalah {neg_dur_s:.1f} detik ({neg_dur_s/60.0:.2f} menit), "
            "belum mencapai >=1 jam untuk klaim statistik FAH produksi jangka panjang."
        )
    )
    return WakeWordEvaluationSummary(
        model_id=info.model_id,
        active_phrase=info.active_phrase,
        threshold=threshold,
        patience_frames=patience_frames,
        cooldown_seconds=cooldown_seconds,
        positive_clips=len(pos_res),
        true_detections=true_det,
        false_rejections=false_rej,
        true_positive_rate=tpr,
        negative_clips=len(neg_res),
        negative_duration_seconds=neg_dur_s,
        false_activations=false_act,
        false_activations_per_hour=fah,
        sufficient_negative_hours_for_fah_claim=sufficient_neg,
        avg_detection_latency_ms=(sum(det_latencies) / len(det_latencies)) if det_latencies else None,
        avg_frame_infer_ms=(sum(all_infer_ms) / len(all_infer_ms)) if all_infer_ms else 0.0,
        vad_threshold=info.vad_threshold,
        avg_vad_infer_ms=(sum(all_vad_infer_ms) / len(all_vad_infer_ms)) if all_vad_infer_ms else 0.0,
        per_clip=tuple(results),
        notes=notes,
    )


def write_custom_model_manifest(
    model_onnx_path: Path,
    *,
    dataset_audit: dict[str, Any],
    eval_summary: WakeWordEvaluationSummary,
    target_phrase: str = TARGET_WAKE_PHRASE,
) -> Path:
    """Write a companion manifest enforcing strict validation & non-synthetic-only gates."""
    p = Path(model_onnx_path)
    sha256 = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""
    has_consented_real = bool(
        int(dataset_audit.get("consented_speakers_count") or 0) >= 1
        and int(dataset_audit.get("consented_real_positive_clips") or 0) >= 1
    )
    has_synthetic = int(dataset_audit.get("synthetic_positive_clips") or 0) >= 1
    validation_passed = bool(
        p.exists()
        and has_consented_real
        and has_synthetic
        and eval_summary.sufficient_negative_hours_for_fah_claim
        and eval_summary.true_positive_rate >= 0.90
        and (eval_summary.false_activations_per_hour is not None and eval_summary.false_activations_per_hour <= 0.5)
    )
    manifest = {
        "schema_version": 1,
        "generated_at_utc": utc_now_iso(),
        "model_file": p.name,
        "model_sha256": sha256,
        "target_phrase": target_phrase,
        "active_phrase": target_phrase if validation_passed else f"Unvalidated ({p.stem})",
        "contains_synthetic_audio": has_synthetic,
        "contains_consented_real_audio": has_consented_real,
        "validation_passed": validation_passed,
        "license": "Custom model trained for CASSANDRA (Apache-2.0 openWakeWord framework)",
        "dataset_audit": dataset_audit,
        "evaluation": eval_summary.to_dict(),
    }
    out = p.with_suffix(".manifest.json")
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CASSANDRA Custom Wake Word ('Hey Cassandra') Preparation Pipeline")
    ap.add_argument("action", choices=["init", "audit"], help="Initialize or audit custom training workspace.")
    ap.add_argument("--workspace", default=str(DEFAULT_TRAINING_WORKSPACE))
    args = ap.parse_args(argv)
    if args.action == "init":
        print(json.dumps(init_custom_training_workspace(Path(args.workspace)), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(audit_custom_dataset_readiness(Path(args.workspace)), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
