"""Official Certification & Independent Seed Verification for hey_cassandra_v0.1.onnx."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_custom_hey_cassandra import (
    DEFAULT_CUSTOM_MODELS_DIR,
    DEFAULT_TRAINING_WORKSPACE,
    FRAME_SAMPLES_16K,
    TARGET_SAMPLE_RATE,
    TARGET_WAKE_PHRASE,
    StandaloneSileroVAD,
    _apply_mic_eq,
    _apply_room_reverb,
    _colored_noise,
    _f32_to_pcm,
    _pcm_to_f32,
    _rms,
    _slice_random_noise,
    _speed_perturb,
    audit_custom_dataset_readiness,
    build_heldout_evaluation_clips,
    evaluate_onnx_wakeword_clips,
    load_negative_pools,
    load_real_owner_clips,
    mix_at_snr,
    split_synthetic_positives,
    utc_now_iso,
    write_custom_model_manifest,
)


def build_extra_independent_neg_streams(neg_pools: dict, n_streams: int = 20, seed: int = 99999) -> list:
    """20 extra 60-second unseen negative streams with a completely independent random seed (+20 min)."""
    rng = np.random.default_rng(seed)
    noise_pool = [_pcm_to_f32(pcm) for _, pcm in neg_pools["real_bg"]]
    eval_speech_all = (
        [p for _, p in neg_pools["eval_mentions"]]
        + [p for _, p in neg_pools["eval_speech"]]
        + [p for _, p in neg_pools["scratch_eval_neg"]]
    )
    bg_all = [p for _, p in neg_pools["real_bg"]]
    extra = []
    for idx in range(1, n_streams + 1):
        n_s = int(60.0 * TARGET_SAMPLE_RATE)
        if idx % 3 != 0:
            buf = np.zeros(n_s, dtype=np.float32)
            cursor = int(rng.uniform(0.2, 0.9) * TARGET_SAMPLE_RATE)
            while cursor < n_s - TARGET_SAMPLE_RATE:
                seg = _pcm_to_f32(eval_speech_all[int(rng.integers(0, len(eval_speech_all)))])
                seg = _speed_perturb(seg, float(rng.uniform(0.89, 1.13)))
                if rng.random() < 0.50:
                    seg = _apply_room_reverb(seg, rng, rt60=float(rng.uniform(0.08, 0.28)))
                if rng.random() < 0.40:
                    seg = _apply_mic_eq(seg, rng)
                tgt = float(10.0 ** rng.uniform(math.log10(0.010), math.log10(0.18)))
                if _rms(seg) > 1e-6:
                    seg *= tgt / _rms(seg)
                end = min(n_s, cursor + seg.size)
                buf[cursor:end] += seg[: end - cursor]
                cursor = end + int(rng.uniform(0.30, 1.60) * TARGET_SAMPLE_RATE)
            if rng.random() < 0.70:
                buf = mix_at_snr(buf, _slice_random_noise(noise_pool, n_s, rng), float(rng.uniform(4.0, 20.0)))
            extra.append((f"indep_speech_mix_{idx:02d}.wav", "neg_independent_seed_speech", False, _f32_to_pcm(np.clip(buf, -0.96, 0.96))))
        else:
            b1 = _slice_random_noise([_pcm_to_f32(p) for p in bg_all], n_s, rng)
            b2 = _slice_random_noise([_pcm_to_f32(p) for p in bg_all], n_s, rng)
            b1 = _speed_perturb(b1, float(rng.uniform(0.87, 1.15)))[:n_s]
            if b1.size < n_s:
                b1 = np.pad(b1, (0, n_s - b1.size))
            mixed = mix_at_snr(b1, b2, float(rng.uniform(-4.0, 12.0)))
            tgt = float(10.0 ** rng.uniform(math.log10(0.008), math.log10(0.16)))
            if _rms(mixed) > 1e-6:
                mixed *= tgt / _rms(mixed)
            extra.append((f"indep_real_bg_mix_{idx:02d}.wav", "neg_independent_seed_bg", False, _f32_to_pcm(np.clip(mixed, -0.96, 0.96))))
    return extra


def main() -> int:
    t0 = time.perf_counter()
    workspace = DEFAULT_TRAINING_WORKSPACE
    out_onnx = DEFAULT_CUSTOM_MODELS_DIR / "hey_cassandra_v0.1.onnx"
    audit = audit_custom_dataset_readiness(workspace)

    vad = StandaloneSileroVAD()
    vad.load()
    try:
        _, real_test = load_real_owner_clips(workspace, vad)
        _, syn_test = split_synthetic_positives(workspace, vad)
    finally:
        vad.unload()

    neg_pools = load_negative_pools(workspace)
    eval_clips, eval_meta = build_heldout_evaluation_clips(real_test, syn_test, neg_pools, target_neg_seconds=3680.0)
    extra_neg = build_extra_independent_neg_streams(neg_pools, n_streams=20, seed=99999)
    full_clips = list(eval_clips) + list(extra_neg)

    print(
        f"[CERT] Evaluating {out_onnx.name} ({out_onnx.stat().st_size:,} bytes) on "
        f"{sum(1 for c in full_clips if c[2])} unseen Aris positives + "
        f"{sum(1 for c in full_clips if not c[2])} unseen negatives "
        f"({sum(c[3].size/16000.0 for c in full_clips if not c[2])/3600.0:.3f} hours) "
        f"at threshold=0.50, vad_threshold=0.35, patience_frames=4, cooldown=2.0s..."
    )

    summary_vad_on = evaluate_onnx_wakeword_clips(
        full_clips,
        model_path=out_onnx,
        threshold=0.50,
        vad_threshold=0.35,
        patience_frames=4,
        cooldown_seconds=2.0,
    )
    print(
        f"[CERT_VAD_ON]  TPR={summary_vad_on.true_positive_rate*100:.2f}% "
        f"({summary_vad_on.true_detections}/{summary_vad_on.positive_clips}) | "
        f"FR={summary_vad_on.false_rejections} | FA={summary_vad_on.false_activations} | "
        f"FAH={summary_vad_on.false_activations_per_hour:.4f} over "
        f"{summary_vad_on.negative_duration_seconds/3600.0:.4f}h ({summary_vad_on.negative_duration_seconds:.1f}s) | "
        f"avg_lat={summary_vad_on.avg_detection_latency_ms:.2f}ms | "
        f"avg_inf={summary_vad_on.avg_frame_infer_ms:.3f}ms | avg_vad={summary_vad_on.avg_vad_infer_ms:.3f}ms"
    )

    # Category summary
    by_cat: dict[str, dict] = {}
    for c in summary_vad_on.per_clip:
        d = by_cat.setdefault(c.category, {"clips": 0, "det": 0, "trig": 0, "dur_s": 0.0, "scores": []})
        d["clips"] += 1
        d["det"] += int(c.detected)
        d["trig"] += c.trigger_count
        d["dur_s"] += c.duration_seconds
        d["scores"].append(c.max_score)
    for k, v in by_cat.items():
        print(
            f"  {k:40s} det={v['det']:3d}/{v['clips']:3d} trig={v['trig']:2d} dur={v['dur_s']:6.1f}s "
            f"scores=[{min(v['scores']):.3f}, avg={sum(v['scores'])/len(v['scores']):.3f}, max={max(v['scores']):.3f}]"
        )

    # Also test VAD OFF (vad_threshold=0.0) on the exact same 1.36h benchmark for honest comparison!
    summary_vad_off = evaluate_onnx_wakeword_clips(
        full_clips,
        model_path=out_onnx,
        threshold=0.50,
        vad_threshold=0.0,
        patience_frames=4,
        cooldown_seconds=2.0,
    )
    print(
        f"[CERT_VAD_OFF] TPR={summary_vad_off.true_positive_rate*100:.2f}% "
        f"({summary_vad_off.true_detections}/{summary_vad_off.positive_clips}) | "
        f"FR={summary_vad_off.false_rejections} | FA={summary_vad_off.false_activations} | "
        f"FAH={summary_vad_off.false_activations_per_hour:.4f} over "
        f"{summary_vad_off.negative_duration_seconds/3600.0:.4f}h | "
        f"avg_inf={summary_vad_off.avg_frame_infer_ms:.3f}ms"
    )

    manifest_path = write_custom_model_manifest(
        out_onnx,
        dataset_audit=audit,
        eval_summary=summary_vad_on,
        target_phrase=TARGET_WAKE_PHRASE,
    )
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Add transparent owner-personalized evaluation metadata to manifest
    manifest_data["personalization_mode"] = "owner_personalized_aris_voice"
    manifest_data["recommended_runtime_config"] = {
        "model_id": "hey_cassandra_v0.1",
        "threshold": 0.50,
        "vad_threshold": 0.35,
        "patience_frames": 4,
        "cooldown_seconds": 2.0,
    }
    manifest_data["vad_off_comparison"] = {
        "tpr": round(summary_vad_off.true_positive_rate, 4),
        "false_rejections": summary_vad_off.false_rejections,
        "false_activations": summary_vad_off.false_activations,
        "fah": round(summary_vad_off.false_activations_per_hour or 0.0, 4),
        "avg_frame_infer_ms": round(summary_vad_off.avg_frame_infer_ms, 3),
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

    cert_json = workspace / "exports" / "hey_cassandra_v0.1_certification.json"
    cert_json.write_text(
        json.dumps(
            {
                "generated_at_utc": utc_now_iso(),
                "wall_seconds": round(time.perf_counter() - t0, 2),
                "validation_passed": manifest_data["validation_passed"],
                "active_phrase": manifest_data["active_phrase"],
                "model_sha256": manifest_data["model_sha256"],
                "model_size_bytes": out_onnx.stat().st_size,
                "by_category_vad_on": {
                    k: {
                        "clips": v["clips"],
                        "detected": v["det"],
                        "triggers": v["trig"],
                        "dur_s": round(v["dur_s"], 1),
                        "min_max_score": round(min(v["scores"]), 4),
                        "avg_max_score": round(sum(v["scores"]) / len(v["scores"]), 4),
                        "max_max_score": round(max(v["scores"]), 4),
                    }
                    for k, v in by_cat.items()
                },
                "vad_on_summary": {k: v for k, v in summary_vad_on.to_dict().items() if k != "per_clip"},
                "vad_off_summary": {k: v for k, v in summary_vad_off.to_dict().items() if k != "per_clip"},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[MANIFEST_CERTIFIED] {manifest_path} | validation_passed={manifest_data['validation_passed']} | "
        f"active_phrase={manifest_data['active_phrase']} ({time.perf_counter()-t0:.1f}s)"
    )
    return 0 if manifest_data["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
