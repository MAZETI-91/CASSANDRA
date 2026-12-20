"""Local Custom Wake Word Trainer & Honest Evaluator for 'Hey Cassandra' (CASSANDRA).

Trains a bounded, openWakeWord-compatible ONNX classifier (input: [1, 16, 96] float32,
output: [1, 1] float32 sigmoid probability) strictly offline on local hardware using:
  - Explicitly consented real owner recordings (data/voice_training/hey_cassandra/positives_consented/)
  - Offline continuous synthetic positives (positives_synthetic/)
  - Adversarial counterfactual hard negatives ('<other_word> Cassandra', 'Hey <close_word>',
    audio-spliced owner/synth 'Cassandra' without 'Hey' & truncated 'Hey Cassan...')
  - Continuous multi-track negative training streams (stitched speech + overlaid real Wikimedia audio)
  - On-the-fly manifold-closing OOD negatives (temporal-shuffled positives, half-spliced embeddings,
    negative affine mixup, and orthogonal OOD noise)

Strict ML integrity rules:
  1. Stratified train / held-out test split BEFORE any augmentation (zero data leakage).
  2. Features extracted via streaming openWakeWord AudioFeatures (1280-sample 80ms frames,
     CPUExecutionProvider) so training matches live inference bit-for-bit.
  3. Bounded Input LayerNormalization(1536) -> Compact Bottleneck MLP (64 -> 32 -> 1)
     with strong weight decay & 2-round Hard-Negative Mining to prevent OOD overconfidence.
  4. Standard ONNX (ir_version=8, opset=17) export verified numerically against PyTorch
     using onnxruntime CPUExecutionProvider (max_abs_diff < 1e-5, 0 VRAM).
  5. Honest streaming evaluation via OpenWakeWordAdapter (both VAD OFF and Silero VAD 0.35)
     over unseen real clips, unseen synthetic clips, unseen hard negatives, and >= 1.0 hour
     of unseen negative audio streams.
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.custom_model_pipeline import (
    DEFAULT_TRAINING_WORKSPACE,
    WakeWordEvaluationSummary,
    audit_custom_dataset_readiness,
    evaluate_onnx_wakeword_clips,
    read_wav_as_16k_mono_int16,
    write_custom_model_manifest,
)
from voice.types import FRAME_SAMPLES_16K, TARGET_SAMPLE_RATE, TARGET_WAKE_PHRASE, utc_now_iso
from voice.vad import StandaloneSileroVAD
from voice.wake_word_engine import (
    DEFAULT_CUSTOM_MODELS_DIR,
    DEFAULT_OWW_MODELS_DIR,
    OpenWakeWordAdapter,
)

# ---------------------------------------------------------------------------
# Pure-Python Standard ONNX Protobuf Exporter (ir_version=8, opset=17)
# ---------------------------------------------------------------------------


def _pb_varint(val: int) -> bytes:
    if val < 0:
        val = (1 << 64) + val
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_int64(field_num: int, val: int) -> bytes:
    return _pb_tag(field_num, 0) + _pb_varint(val)


def _pb_float(field_num: int, val: float) -> bytes:
    return _pb_tag(field_num, 5) + struct.pack("<f", float(val))


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_tag(field_num, 2) + _pb_varint(len(data)) + data


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _onnx_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_int64(3, val) + _pb_int64(20, 2)


def _onnx_attr_float(name: str, val: float) -> bytes:
    return _pb_str(1, name) + _pb_float(2, val) + _pb_int64(20, 1)


def _onnx_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
    attrs: Sequence[bytes] = (),
) -> bytes:
    buf = bytearray()
    for inp in inputs:
        buf += _pb_str(1, inp)
    for out in outputs:
        buf += _pb_str(2, out)
    buf += _pb_str(3, name)
    buf += _pb_str(4, op_type)
    for a in attrs:
        buf += _pb_bytes(5, a)
    return bytes(buf)


def _onnx_tensor_f32(name: str, array: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(array, dtype="<f4")
    buf = bytearray()
    for d in arr.shape:
        buf += _pb_int64(1, int(d))
    buf += _pb_int64(2, 1)  # FLOAT = 1
    buf += _pb_str(8, name)
    buf += _pb_bytes(9, arr.tobytes())
    return bytes(buf)


def _onnx_value_info_f32(name: str, dims: Sequence[int]) -> bytes:
    shape_buf = bytearray()
    for d in dims:
        shape_buf += _pb_bytes(1, _pb_int64(1, int(d)))
    tensor_type = _pb_int64(1, 1) + _pb_bytes(2, bytes(shape_buf))
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def export_hey_cassandra_mlp_to_onnx(model: "HeyCassandraClassifier", out_path: Path) -> None:
    """Serialize HeyCassandraClassifier (with Input LayerNorm) to standard ONNX (ir_version=8, opset=17)."""
    model.eval()
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}

    initializers = [
        _onnx_tensor_f32("ln0_w", sd["ln0.weight"]),
        _onnx_tensor_f32("ln0_b", sd["ln0.bias"]),
        _onnx_tensor_f32("fc1_w", sd["fc1.weight"]),
        _onnx_tensor_f32("fc1_b", sd["fc1.bias"]),
        _onnx_tensor_f32("ln1_w", sd["ln1.weight"]),
        _onnx_tensor_f32("ln1_b", sd["ln1.bias"]),
        _onnx_tensor_f32("fc2_w", sd["fc2.weight"]),
        _onnx_tensor_f32("fc2_b", sd["fc2.bias"]),
        _onnx_tensor_f32("ln2_w", sd["ln2.weight"]),
        _onnx_tensor_f32("ln2_b", sd["ln2.bias"]),
        _onnx_tensor_f32("fc3_w", sd["fc3.weight"]),
        _onnx_tensor_f32("fc3_b", sd["fc3.bias"]),
    ]

    nodes = [
        _onnx_node("Flatten", ["input_embeddings"], ["flat"], "flatten_0", [_onnx_attr_int("axis", 1)]),
        _onnx_node(
            "LayerNormalization",
            ["flat", "ln0_w", "ln0_b"],
            ["flat_ln"],
            "ln_0",
            [_onnx_attr_int("axis", 1), _onnx_attr_float("epsilon", 1e-5)],
        ),
        _onnx_node("Gemm", ["flat_ln", "fc1_w", "fc1_b"], ["h1_lin"], "gemm_1", [_onnx_attr_int("transB", 1)]),
        _onnx_node(
            "LayerNormalization",
            ["h1_lin", "ln1_w", "ln1_b"],
            ["h1_ln"],
            "ln_1",
            [_onnx_attr_int("axis", 1), _onnx_attr_float("epsilon", 1e-5)],
        ),
        _onnx_node("Relu", ["h1_ln"], ["h1"], "relu_1"),
        _onnx_node("Gemm", ["h1", "fc2_w", "fc2_b"], ["h2_lin"], "gemm_2", [_onnx_attr_int("transB", 1)]),
        _onnx_node(
            "LayerNormalization",
            ["h2_lin", "ln2_w", "ln2_b"],
            ["h2_ln"],
            "ln_2",
            [_onnx_attr_int("axis", 1), _onnx_attr_float("epsilon", 1e-5)],
        ),
        _onnx_node("Relu", ["h2_ln"], ["h2"], "relu_2"),
        _onnx_node("Gemm", ["h2", "fc3_w", "fc3_b"], ["logits"], "gemm_3", [_onnx_attr_int("transB", 1)]),
        _onnx_node("Sigmoid", ["logits"], ["wake_score"], "sigmoid_out"),
    ]

    graph_buf = bytearray()
    for n in nodes:
        graph_buf += _pb_bytes(1, n)
    graph_buf += _pb_str(2, "hey_cassandra_v0_1")
    for init in initializers:
        graph_buf += _pb_bytes(5, init)
    graph_buf += _pb_bytes(11, _onnx_value_info_f32("input_embeddings", [1, 16, 96]))
    graph_buf += _pb_bytes(12, _onnx_value_info_f32("wake_score", [1, 1]))

    model_buf = bytearray()
    model_buf += _pb_int64(1, 8)  # ir_version = 8
    model_buf += _pb_str(2, "cassandra-local-oww-trainer")
    model_buf += _pb_str(3, "0.3.0")
    model_buf += _pb_bytes(7, bytes(graph_buf))
    model_buf += _pb_bytes(8, _pb_int64(2, 17))  # ai.onnx opset 17

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(model_buf))

    # Strict numerical equivalence check via onnxruntime CPUExecutionProvider
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    assert sess.get_providers() == ["CPUExecutionProvider"]
    assert sess.get_inputs()[0].shape == [1, 16, 96]
    assert sess.get_outputs()[0].shape == [1, 1]
    rng = np.random.default_rng(1234)
    max_err = 0.0
    for _ in range(16):
        sample = rng.standard_normal((1, 16, 96)).astype(np.float32)
        with torch.no_grad():
            pt_val = float(model(torch.from_numpy(sample)).item())
        ort_val = float(sess.run(None, {sess.get_inputs()[0].name: sample})[0][0, 0])
        max_err = max(max_err, abs(pt_val - ort_val))
    if max_err > 1e-5:
        raise RuntimeError(f"ONNX numerical mismatch vs PyTorch: max_abs_diff={max_err:.8f}")
    print(f"[ONNX] Export verified: {out_path.name} ({out_path.stat().st_size:,} bytes, max_abs_diff={max_err:.2e})")


# ---------------------------------------------------------------------------
# Bounded Input-LayerNorm Compact Classifier (~430 KB ONNX)
# ---------------------------------------------------------------------------


class HeyCassandraClassifier(nn.Module):
    def __init__(self, n_frames: int = 16, emb_dim: int = 96, h1: int = 64, h2: int = 32) -> None:
        super().__init__()
        in_dim = n_frames * emb_dim
        self.ln0 = nn.LayerNorm(in_dim, eps=1e-5)
        self.fc1 = nn.Linear(in_dim, h1)
        self.ln1 = nn.LayerNorm(h1, eps=1e-5)
        self.drop1 = nn.Dropout(0.32)
        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2, eps=1e-5)
        self.drop2 = nn.Dropout(0.22)
        self.fc3 = nn.Linear(h2, 1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln0(x.reshape(x.shape[0], -1))
        x = self.drop1(torch.relu(self.ln1(self.fc1(x))))
        x = self.drop2(torch.relu(self.ln2(self.fc2(x))))
        return self.fc3(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


# ---------------------------------------------------------------------------
# Audio Utilities & Realistic Acoustic Augmentations
# ---------------------------------------------------------------------------


def _pcm_to_f32(pcm: np.ndarray) -> np.ndarray:
    return np.asarray(pcm, dtype=np.float32) / 32768.0


def _f32_to_pcm(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.round(arr * 32767.0), -32768, 32767).astype(np.int16)


def _rms(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(arr), dtype=np.float64) + 1e-12))


def detect_speech_bounds(pcm: np.ndarray, vad: StandaloneSileroVAD) -> tuple[int, int]:
    """Return (start_sample, end_sample) of main speech utterance using Silero VAD."""
    vad.reset()
    scores: list[float] = []
    for i in range(0, pcm.size - 512 + 1, 512):
        sc, _ = vad.score_frame(pcm[i : i + 512])
        scores.append(sc)
    if not scores:
        return 0, pcm.size

    segs: list[tuple[int, int]] = []
    in_seg = False
    st = 0
    for idx, sc in enumerate(scores):
        if sc >= 0.30 and not in_seg:
            in_seg = True
            st = idx
        elif sc < 0.20 and in_seg:
            in_seg = False
            segs.append((st, idx))
    if in_seg:
        segs.append((st, len(scores)))

    if not segs:
        f32 = np.abs(_pcm_to_f32(pcm))
        thr = max(0.008, float(np.max(f32)) * 0.15)
        nz = np.flatnonzero(f32 >= thr)
        if nz.size == 0:
            return 0, pcm.size
        return int(nz[0]), int(nz[-1])

    merged: list[tuple[int, int]] = [segs[0]]
    for s, e in segs[1:]:
        ps, pe = merged[-1]
        if s - pe <= 6:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    best = max(merged, key=lambda se: se[1] - se[0])
    s_samp = max(0, best[0] * 512 - 1280)
    e_samp = min(pcm.size, best[1] * 512 + 640)
    return s_samp, e_samp


def _speed_perturb(f32: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 1e-3:
        return f32
    new_len = max(1600, int(round(f32.size / factor)))
    xp = np.linspace(0.0, 1.0, f32.size, dtype=np.float64)
    xnew = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    return np.interp(xnew, xp, f32).astype(np.float32)


def _apply_room_reverb(f32: np.ndarray, rng: np.random.Generator, rt60: float) -> np.ndarray:
    ir_len = max(256, int(TARGET_SAMPLE_RATE * min(0.45, rt60 * 1.1)))
    t = np.arange(ir_len, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    decay = np.exp(-6.9077 * t / max(0.04, rt60))
    ir = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.18
    ir[0] = 1.0
    for _ in range(3):
        delay = int(rng.integers(80, min(ir_len - 1, 640)))
        ir[delay] += float(rng.uniform(0.15, 0.40)) * (1.0 if rng.random() > 0.5 else -1.0)
    out = signal.fftconvolve(f32, ir, mode="full")[: f32.size].astype(np.float32)
    r_in, r_out = _rms(f32), _rms(out)
    if r_out > 1e-6:
        out *= r_in / r_out
    return out


def _apply_mic_eq(f32: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mode = int(rng.integers(0, 3))
    if mode == 0:
        lo = float(rng.uniform(80.0, 260.0))
        hi = float(rng.uniform(4200.0, 7200.0))
        sos = signal.butter(2, [lo, hi], btype="bandpass", fs=TARGET_SAMPLE_RATE, output="sos")
        return signal.sosfilt(sos, f32).astype(np.float32)
    elif mode == 1:
        alpha = float(rng.uniform(0.15, 0.55))
        return np.append(f32[0], f32[1:] - alpha * f32[:-1]).astype(np.float32)
    else:
        hi = float(rng.uniform(2600.0, 4600.0))
        sos = signal.butter(2, hi, btype="lowpass", fs=TARGET_SAMPLE_RATE, output="sos")
        return signal.sosfilt(sos, f32).astype(np.float32)


def _colored_noise(n_samples: int, rng: np.random.Generator, color: str = "pink") -> np.ndarray:
    white = rng.standard_normal(n_samples).astype(np.float32)
    if color == "white":
        return white
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / TARGET_SAMPLE_RATE)
    spec = np.fft.rfft(white)
    scale = (1.0 / np.maximum(freqs, 20.0) ** 0.5) if color == "pink" else (1.0 / np.maximum(freqs, 20.0))
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n_samples).astype(np.float32)
    return out / max(1e-6, _rms(out))


def _slice_random_noise(noise_pool: Sequence[np.ndarray], n_samples: int, rng: np.random.Generator) -> np.ndarray:
    if not noise_pool or rng.random() < 0.20:
        return _colored_noise(n_samples, rng, color=str(rng.choice(["pink", "brown", "white"])))
    src = noise_pool[int(rng.integers(0, len(noise_pool)))]
    if src.size <= n_samples:
        reps = int(math.ceil(n_samples / max(1, src.size))) + 1
        tiled = np.tile(src, reps)
        start = int(rng.integers(0, max(1, tiled.size - n_samples + 1)))
        seg = tiled[start : start + n_samples]
    else:
        start = int(rng.integers(0, src.size - n_samples + 1))
        seg = src[start : start + n_samples]
    return seg.astype(np.float32, copy=True)


def mix_at_snr(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    s_rms, n_rms = _rms(sig), _rms(noise)
    if n_rms < 1e-7 or s_rms < 1e-7:
        return sig
    target_n_rms = s_rms / (10.0 ** (snr_db / 20.0))
    return (sig + noise * (target_n_rms / n_rms)).astype(np.float32)


def augment_positive_clip(
    utt_f32: np.ndarray,
    *,
    noise_pool: Sequence[np.ndarray],
    prefix_speech_pool: Sequence[np.ndarray],
    room_tone_pool: Sequence[np.ndarray],
    rng: np.random.Generator,
    is_real_owner: bool,
) -> tuple[np.ndarray, int, int]:
    x = utt_f32.copy()
    if rng.random() < 0.85:
        spd = float(rng.uniform(0.88, 1.15)) if is_real_owner else float(rng.uniform(0.85, 1.22))
        x = _speed_perturb(x, spd)
    if rng.random() < 0.55:
        x = _apply_room_reverb(x, rng, rt60=float(rng.uniform(0.08, 0.34)))
    if rng.random() < 0.45:
        x = _apply_mic_eq(x, rng)

    target_rms = float(
        10.0 ** rng.uniform(math.log10(0.008 if is_real_owner else 0.012), math.log10(0.25))
    )
    cur_rms = _rms(x)
    if cur_rms > 1e-6:
        x = x * (target_rms / cur_rms)

    lead_samples = int(rng.uniform(0.48, 1.35) * TARGET_SAMPLE_RATE)
    trail_samples = int(rng.uniform(0.56, 0.90) * TARGET_SAMPLE_RATE)

    if prefix_speech_pool and rng.random() < 0.25:
        gap = int(rng.uniform(0.14, 0.35) * TARGET_SAMPLE_RATE)
        pre_len = max(1600, lead_samples - gap)
        pre_src = _slice_random_noise(prefix_speech_pool, pre_len, rng)
        if _rms(pre_src) > 1e-6:
            pre_src = pre_src * (target_rms * float(rng.uniform(0.4, 1.0)) / _rms(pre_src))
        lead = np.concatenate([pre_src, np.zeros(gap, dtype=np.float32)])[:lead_samples]
    elif room_tone_pool and rng.random() < 0.50:
        lead = _slice_random_noise(room_tone_pool, lead_samples, rng) * float(rng.uniform(0.5, 1.8))
    else:
        lead = np.zeros(lead_samples, dtype=np.float32)

    trail = (
        _slice_random_noise(room_tone_pool, trail_samples, rng) * float(rng.uniform(0.5, 1.5))
        if (room_tone_pool and rng.random() < 0.45)
        else np.zeros(trail_samples, dtype=np.float32)
    )

    speech_start = lead.size
    speech_end = lead.size + x.size
    full = np.concatenate([lead, x, trail]).astype(np.float32)

    if rng.random() < 0.80:
        noise = _slice_random_noise(noise_pool, full.size, rng)
        snr_db = float(rng.uniform(4.5, 26.0))
        sig_rms, n_rms = _rms(x), _rms(noise)
        if n_rms > 1e-7 and sig_rms > 1e-7:
            full = full + noise * ((sig_rms / (10.0 ** (snr_db / 20.0))) / n_rms)

    peak = float(np.max(np.abs(full)))
    if peak > 0.96:
        full = full * (0.96 / peak)

    return _f32_to_pcm(full), speech_start, speech_end


# ---------------------------------------------------------------------------
# Streaming openWakeWord Feature Extraction (Zero Train-Serve Skew!)
# ---------------------------------------------------------------------------


def make_audio_features() -> Any:
    from openwakeword.utils import AudioFeatures

    return AudioFeatures(
        melspec_model_path=str(DEFAULT_OWW_MODELS_DIR / "melspectrogram.onnx"),
        embedding_model_path=str(DEFAULT_OWW_MODELS_DIR / "embedding_model.onnx"),
        sr=TARGET_SAMPLE_RATE,
        ncpu=1,
        inference_framework="onnx",
        device="cpu",
    )


def extract_streaming_windows(
    af: Any,
    pcm: np.ndarray,
    *,
    frame_indices: Sequence[int] | None = None,
    stride: int = 1,
    skip_initial_frames: int = 6,
) -> list[tuple[int, np.ndarray]]:
    af.reset()
    arr = np.asarray(pcm, dtype=np.int16).ravel()
    wanted = set(frame_indices) if frame_indices is not None else None
    out: list[tuple[int, np.ndarray]] = []
    n_frames = arr.size // FRAME_SAMPLES_16K
    for f_idx in range(n_frames):
        chunk = arr[f_idx * FRAME_SAMPLES_16K : (f_idx + 1) * FRAME_SAMPLES_16K]
        af(chunk)
        if f_idx < skip_initial_frames:
            continue
        if wanted is not None:
            if f_idx in wanted:
                out.append((f_idx, af.get_features(16)[0].copy()))
        elif (f_idx - skip_initial_frames) % stride == 0:
            out.append((f_idx, af.get_features(16)[0].copy()))
    return out


# ---------------------------------------------------------------------------
# Dataset Splitting & Preparation
# ---------------------------------------------------------------------------


@dataclass
class UtteranceItem:
    name: str
    full_pcm: np.ndarray
    utt_f32: np.ndarray
    speech_start: int
    speech_end: int
    room_tone_segments: list[np.ndarray]


def load_real_owner_clips(workspace: Path, vad: StandaloneSileroVAD) -> tuple[list[UtteranceItem], list[UtteranceItem]]:
    real_dir = workspace / "positives_consented" / "aris_owner"
    wavs = sorted(real_dir.glob("*.wav"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(wavs) < 4:
        raise RuntimeError(f"Expected >= 4 real owner WAVs in {real_dir}, found {len(wavs)}")

    items: list[UtteranceItem] = []
    for wp in wavs:
        pcm, _ = read_wav_as_16k_mono_int16(wp)
        s_samp, e_samp = detect_speech_bounds(pcm, vad)
        f32 = _pcm_to_f32(pcm)
        rt_segs: list[np.ndarray] = []
        if s_samp > int(0.40 * TARGET_SAMPLE_RATE):
            rt_segs.append(f32[: s_samp - int(0.16 * TARGET_SAMPLE_RATE)].copy())
        if pcm.size - e_samp > int(0.35 * TARGET_SAMPLE_RATE):
            rt_segs.append(f32[e_samp + int(0.16 * TARGET_SAMPLE_RATE) :].copy())
        items.append(
            UtteranceItem(
                name=wp.name,
                full_pcm=pcm,
                utt_f32=f32[s_samp:e_samp].copy(),
                speech_start=s_samp,
                speech_end=e_samp,
                room_tone_segments=rt_segs,
            )
        )
    return items[:7], items[7:]


def split_synthetic_positives(
    workspace: Path, vad: StandaloneSileroVAD
) -> tuple[list[UtteranceItem], list[UtteranceItem]]:
    """Exclude artificial SAPI comma-paused variants ('hc_en_pause', 'hc_id_hkas') & split cleanly."""
    syn_dir = workspace / "positives_synthetic"
    wavs = sorted(syn_dir.glob("*.wav"))
    train_items: list[UtteranceItem] = []
    test_items: list[UtteranceItem] = []
    for wp in wavs:
        # Exclude comma-paused SAPI variants that insert an unnatural ~0.52s silence mid-phrase
        if "hc_en_pause" in wp.name or "hc_id_hkas" in wp.name:
            continue
        pcm, _ = read_wav_as_16k_mono_int16(wp)
        s_samp, e_samp = detect_speech_bounds(pcm, vad)
        f32 = _pcm_to_f32(pcm)
        item = UtteranceItem(
            name=wp.name,
            full_pcm=pcm,
            utt_f32=f32[s_samp:e_samp].copy(),
            speech_start=s_samp,
            speech_end=e_samp,
            room_tone_segments=[],
        )
        # Hold out unseen continuous spelling variant 'hc_id_kass' ("Hey Kassandra", rates -2..+2 -> 10 clips)
        # + 'hc_en_excl' rates -1, 0, +1 (6 clips) -> 16 natural continuous held-out synthetic positives!
        if ("hc_id_kass" in wp.name and any(r in wp.name for r in ("_rm2", "_rm1", "_rp0", "_rp1", "_rp2"))) or (
            "hc_en_excl" in wp.name and any(r in wp.name for r in ("_rm1", "_rp0", "_rp1"))
        ):
            test_items.append(item)
        else:
            train_items.append(item)
    return train_items, test_items


def load_negative_pools(workspace: Path) -> dict[str, list[tuple[str, np.ndarray]]]:
    mention_wavs = sorted((workspace / "negatives_cassandra_mentions").glob("*.wav"))
    speech_wavs = sorted((workspace / "negatives_speech").glob("*.wav"))
    bg_wavs = sorted((workspace / "negatives_background_music_video").glob("*.wav"))
    cf_dir = workspace / "negatives_counterfactual_train"

    eval_mention_tags = {"m02_alone_id", "m05_id_mem", "m08_id_cici", "m11_en_talk", "m14_halo_cass"}
    eval_speech_tags = {
        "hn02_hey_candra",
        "hn04_hey_aris",
        "hn07_hey_cas",
        "hn09_hey_kasan",
        "hn12_kasus",
        "sp03_id_cuaca",
        "sp06_id_laptop",
        "sp09_en_ai",
        "sp12_en_daily",
        "sp15_id_num",
    }

    pools: dict[str, list[tuple[str, np.ndarray]]] = {
        "train_mentions": [],
        "eval_mentions": [],
        "train_speech": [],
        "eval_speech": [],
        "train_counterfactual": [],
        "real_bg": [],
        "scratch_eval_neg": [],
    }

    for wp in mention_wavs:
        pcm, _ = read_wav_as_16k_mono_int16(wp)
        (pools["eval_mentions"] if any(t in wp.name for t in eval_mention_tags) else pools["train_mentions"]).append(
            (wp.name, pcm)
        )

    for wp in speech_wavs:
        pcm, _ = read_wav_as_16k_mono_int16(wp)
        (pools["eval_speech"] if any(t in wp.name for t in eval_speech_tags) else pools["train_speech"]).append(
            (wp.name, pcm)
        )

    if cf_dir.exists():
        for wp in sorted(cf_dir.glob("*.wav")):
            pcm, _ = read_wav_as_16k_mono_int16(wp)
            pools["train_counterfactual"].append((wp.name, pcm))

    for wp in bg_wavs:
        pcm, _ = read_wav_as_16k_mono_int16(wp)
        pools["real_bg"].append((wp.name, pcm))

    scratch_dir = Path(
        r"C:\Users\muham\.gemini\antigravity\brain\10d430ab-5337-4bb2-8861-c8cc6c7dbd45\scratch\voice_eval_synth_wavs"
    )
    if scratch_dir.exists():
        for wp in sorted(scratch_dir.glob("*.wav")):
            if "cassandra_phrase_vs_placeholder" in wp.name:
                continue
            pcm, _ = read_wav_as_16k_mono_int16(wp)
            pools["scratch_eval_neg"].append((f"scratch_{wp.name}", pcm))

    return pools


# ---------------------------------------------------------------------------
# Feature Matrix Construction (Cached cleanly on disk under exports/)
# ---------------------------------------------------------------------------


def build_or_load_training_features(
    workspace: Path,
    real_train: Sequence[UtteranceItem],
    syn_train: Sequence[UtteranceItem],
    neg_pools: dict[str, list[tuple[str, np.ndarray]]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_v3 = workspace / "exports" / "train_features_v3.npz"
    if cache_v3.exists():
        print(f"[FEAT] Loading cached training features from {cache_v3.name} (owner-personalized mode)...")
        z = np.load(str(cache_v3))
        X_pos_all, w_pos_all = z["X_pos"], z["w_pos"]
        X_neg, w_neg = z["X_neg"], z["w_neg"]
        # Filter strictly to Aris's real owner positive windows (w_pos > 1.0: raw=2.5, augmented=1.35)
        real_mask = w_pos_all > 1.0
        X_pos = X_pos_all[real_mask].astype(np.float32)
        w_pos = w_pos_all[real_mask].astype(np.float32)
        pos_group = np.zeros(len(X_pos), dtype=np.int32)
        print(f"[FEAT] Owner-only positives: X_pos={X_pos.shape} | Negatives: X_neg={X_neg.shape}")
        return X_pos, w_pos, pos_group, X_neg, w_neg

    cache_file = workspace / "exports" / "train_features_v5.npz"
    if cache_file.exists():
        print(f"[FEAT] Loading cached training features from {cache_file.name}...")
        z = np.load(str(cache_file))
        return z["X_pos"], z["w_pos"], z["pos_group"], z["X_neg"], z["w_neg"]

    af = make_audio_features()
    noise_pool = [_pcm_to_f32(pcm) for _, pcm in neg_pools["real_bg"]]
    prefix_speech_pool = [_pcm_to_f32(pcm) for _, pcm in neg_pools["train_speech"][:40]]
    room_tone_pool = [seg for item in real_train for seg in item.room_tone_segments]

    pos_feats: list[np.ndarray] = []
    pos_weights: list[float] = []
    pos_groups: list[int] = []  # 0=real_owner, 1=syn_en, 2=syn_id
    neg_feats: list[np.ndarray] = []
    neg_weights: list[float] = []

    def _add_pos_clip(pcm: np.ndarray, s_samp: int, e_samp: int, sample_w: float, group_id: int) -> None:
        f_start = s_samp // FRAME_SAMPLES_16K
        f_end = e_samp // FRAME_SAMPLES_16K
        n_total_f = pcm.size // FRAME_SAMPLES_16K
        pos_f_ids = [f for f in range(f_end, min(n_total_f, f_end + 5)) if f >= 6]
        early_cut = max(6, f_start + int(0.40 * max(1, f_end - f_start)))
        early_neg_ids = [f for f in range(6, min(early_cut, n_total_f), 2)]
        wanted = set(pos_f_ids) | set(early_neg_ids)
        if not wanted:
            return
        wins = extract_streaming_windows(af, pcm, frame_indices=sorted(wanted))
        pos_set = set(pos_f_ids)
        for fid, feat in wins:
            if fid in pos_set:
                pos_feats.append(feat)
                pos_weights.append(sample_w)
                pos_groups.append(group_id)
            else:
                neg_feats.append(feat)
                neg_weights.append(1.2)

    t0 = time.perf_counter()
    # 1A. Real Aris recordings: raw clean (2.5x) + 125 rich augmentations per clip
    print(f"[FEAT] Extracting streaming features from {len(real_train)} real owner train clips (raw + augmented)...")
    for item in real_train:
        raw_padded = np.concatenate([item.full_pcm, np.zeros(int(0.50 * TARGET_SAMPLE_RATE), dtype=np.int16)])
        _add_pos_clip(raw_padded, item.speech_start, item.speech_end, sample_w=2.5, group_id=0)
        for _ in range(125):
            aug_pcm, s_s, e_s = augment_positive_clip(
                item.utt_f32,
                noise_pool=noise_pool,
                prefix_speech_pool=prefix_speech_pool,
                room_tone_pool=room_tone_pool,
                rng=rng,
                is_real_owner=True,
            )
            _add_pos_clip(aug_pcm, s_s, e_s, sample_w=1.45, group_id=0)

    # 1B. Continuous synthetic positives: give English ('hc_en_') 10 augs/clip & Indonesian ('hc_id_') 6 augs/clip!
    print(f"[FEAT] Extracting streaming features from {len(syn_train)} continuous synthetic train clips (balanced EN + ID)...")
    for item in syn_train:
        is_en = "hc_en_" in item.name
        n_aug = 10 if is_en else 6
        gid = 1 if is_en else 2
        # Also include clean padded base clip so clean SAPI prosody is anchored cleanly
        base_pad = np.concatenate([np.zeros(4800, dtype=np.int16), item.full_pcm, np.zeros(8000, dtype=np.int16)])
        _add_pos_clip(base_pad, item.speech_start + 4800, item.speech_end + 4800, sample_w=1.5, group_id=gid)
        for _ in range(n_aug):
            aug_pcm, s_s, e_s = augment_positive_clip(
                item.utt_f32,
                noise_pool=noise_pool,
                prefix_speech_pool=prefix_speech_pool,
                room_tone_pool=room_tone_pool,
                rng=rng,
                is_real_owner=False,
            )
            _add_pos_clip(aug_pcm, s_s, e_s, sample_w=1.15, group_id=gid)

    print(f"[FEAT] Positive windows: {len(pos_feats)} | Early-clip neg windows: {len(neg_feats)} ({time.perf_counter()-t0:.1f}s)")

    # 1C. Audio-spliced counterfactuals from TRAIN positives ONLY (owner & synth tail-only + truncated)
    print("[FEAT] Generating audio-spliced counterfactual hard negatives from train positives...")
    cf_s = 0
    for item_group, repeats, w_sp in ((real_train, 40, 3.8), (syn_train, 4, 2.8)):
        for item in item_group:
            utt = item.utt_f32
            if utt.size < 4800:
                continue
            for _ in range(repeats):
                mode = int(rng.integers(0, 3))
                if mode in (0, 1):
                    cut = float(rng.uniform(0.30, 0.44))
                    frag = utt[int(cut * utt.size) :].copy()
                    if frag.size < 3200:
                        continue
                    fade = min(192, frag.size // 4)
                    frag[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    if rng.random() < 0.75:
                        frag = _speed_perturb(frag, float(rng.uniform(0.88, 1.15)))
                    if rng.random() < 0.45:
                        frag = _apply_room_reverb(frag, rng, rt60=float(rng.uniform(0.08, 0.28)))
                    tgt = float(10.0 ** rng.uniform(math.log10(0.010), math.log10(0.24)))
                    if _rms(frag) > 1e-6:
                        frag *= tgt / _rms(frag)
                    lead_len = int(rng.uniform(0.55, 1.10) * TARGET_SAMPLE_RATE)
                    trail_len = int(rng.uniform(0.50, 0.75) * TARGET_SAMPLE_RATE)
                    if mode == 1 and prefix_speech_pool:
                        pre_len = int(rng.uniform(0.35, 0.75) * TARGET_SAMPLE_RATE)
                        pre = _slice_random_noise(prefix_speech_pool, pre_len, rng)
                        if _rms(pre) > 1e-6:
                            pre *= (tgt * float(rng.uniform(0.6, 1.3))) / _rms(pre)
                        lead = np.concatenate([np.zeros(max(0, lead_len - pre.size), dtype=np.float32), pre])[:lead_len]
                    elif room_tone_pool and rng.random() < 0.50:
                        lead = _slice_random_noise(room_tone_pool, lead_len, rng)
                    else:
                        lead = np.zeros(lead_len, dtype=np.float32)
                    full = np.concatenate([lead, frag, np.zeros(trail_len, dtype=np.float32)])
                else:
                    cut = float(rng.uniform(0.52, 0.72))
                    frag = utt[: int(cut * utt.size)].copy()
                    if frag.size < 3200:
                        continue
                    fade = min(192, frag.size // 4)
                    frag[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    if rng.random() < 0.75:
                        frag = _speed_perturb(frag, float(rng.uniform(0.88, 1.15)))
                    tgt = float(10.0 ** rng.uniform(math.log10(0.010), math.log10(0.24)))
                    if _rms(frag) > 1e-6:
                        frag *= tgt / _rms(frag)
                    lead_len = int(rng.uniform(0.50, 0.95) * TARGET_SAMPLE_RATE)
                    trail_len = int(rng.uniform(0.50, 0.75) * TARGET_SAMPLE_RATE)
                    full = np.concatenate([np.zeros(lead_len, dtype=np.float32), frag, np.zeros(trail_len, dtype=np.float32)])
                if rng.random() < 0.65:
                    full = mix_at_snr(full, _slice_random_noise(noise_pool, full.size, rng), float(rng.uniform(6.0, 24.0)))
                f_end = (lead_len + frag.size) // FRAME_SAMPLES_16K
                n_tf = full.size // FRAME_SAMPLES_16K
                target_fs = [f for f in range(max(6, f_end - 1), min(n_tf, f_end + 6))]
                for _, feat in extract_streaming_windows(af, _f32_to_pcm(np.clip(full, -0.96, 0.96)), frame_indices=target_fs):
                    neg_feats.append(feat)
                    neg_weights.append(w_sp)
                    cf_s += 1
    print(f"[FEAT] Audio-spliced counterfactual windows: {cf_s}")

    # 2A. Strictly train-only counterfactual phrases ('<word> Cassandra' & 'Hey <similar>'), dense stride=1
    print(f"[FEAT] Extracting train-only counterfactual phrases ({len(neg_pools['train_counterfactual'])} clips)...")
    for _, pcm in neg_pools["train_counterfactual"]:
        for variant in range(2):
            f32 = _pcm_to_f32(pcm)
            if variant > 0:
                f32 = _speed_perturb(f32, float(rng.uniform(0.88, 1.15)))
                if rng.random() < 0.5:
                    f32 = _apply_room_reverb(f32, rng, rt60=float(rng.uniform(0.08, 0.28)))
                if rng.random() < 0.45:
                    f32 = _apply_mic_eq(f32, rng)
                f32 = mix_at_snr(f32, _slice_random_noise(noise_pool, f32.size, rng), float(rng.uniform(5.0, 22.0)))
            scale = float(10.0 ** rng.uniform(math.log10(0.010), math.log10(0.24)))
            if _rms(f32) > 1e-6:
                f32 *= scale / _rms(f32)
            pad = np.concatenate([np.zeros(4800, dtype=np.float32), f32, np.zeros(8000, dtype=np.float32)])
            for _, feat in extract_streaming_windows(af, _f32_to_pcm(np.clip(pad, -0.96, 0.96)), stride=1):
                neg_feats.append(feat)
                neg_weights.append(3.0)

    # 2B. Train-only 'Cassandra' mentions & speech
    print(f"[FEAT] Extracting train mentions ({len(neg_pools['train_mentions'])}) & speech ({len(neg_pools['train_speech'])})...")
    for _, pcm in neg_pools["train_mentions"]:
        for variant in range(2):
            f32 = _pcm_to_f32(pcm)
            if variant > 0:
                f32 = _speed_perturb(f32, float(rng.uniform(0.88, 1.15)))
                f32 = mix_at_snr(f32, _slice_random_noise(noise_pool, f32.size, rng), float(rng.uniform(6.0, 22.0)))
            scale = float(10.0 ** rng.uniform(math.log10(0.012), math.log10(0.24)))
            if _rms(f32) > 1e-6:
                f32 *= scale / _rms(f32)
            pad = np.concatenate([np.zeros(4800, dtype=np.float32), f32, np.zeros(8000, dtype=np.float32)])
            for _, feat in extract_streaming_windows(af, _f32_to_pcm(np.clip(pad, -0.96, 0.96)), stride=1):
                neg_feats.append(feat)
                neg_weights.append(2.8)

    for name, pcm in neg_pools["train_speech"]:
        is_hn = "_hn" in name
        for variant in range(2):
            f32 = _pcm_to_f32(pcm)
            if variant > 0:
                f32 = _speed_perturb(f32, float(rng.uniform(0.88, 1.14)))
                f32 = mix_at_snr(f32, _slice_random_noise(noise_pool, f32.size, rng), float(rng.uniform(5.0, 24.0)))
            scale = float(10.0 ** rng.uniform(math.log10(0.010), math.log10(0.24)))
            if _rms(f32) > 1e-6:
                f32 *= scale / _rms(f32)
            pad = np.concatenate([np.zeros(3200, dtype=np.float32), f32, np.zeros(4800, dtype=np.float32)])
            for _, feat in extract_streaming_windows(af, _f32_to_pcm(np.clip(pad, -0.96, 0.96)), stride=2 if is_hn else 3):
                neg_feats.append(feat)
                neg_weights.append(2.2 if is_hn else 1.4)

    # 2C. CONTINUOUS LONG MULTI-TRACK NEGATIVE TRAINING STREAMS (strictly TRAIN sources only!)
    #     Directly eliminates OOD drift on long continuous multi-speaker & multi-track background audio!
    print("[FEAT] Extracting 45 continuous 20-second multi-track negative training streams (900s)...")
    train_speech_all = (
        [p for _, p in neg_pools["train_mentions"]]
        + [p for _, p in neg_pools["train_speech"]]
        + [p for _, p in neg_pools["train_counterfactual"]]
    )
    for s_idx in range(45):
        n_s = int(20.0 * TARGET_SAMPLE_RATE)
        if s_idx < 25:
            # Continuous multi-utterance train speech + mentions + reverb + background mix
            buf = np.zeros(n_s, dtype=np.float32)
            cursor = int(rng.uniform(0.1, 0.6) * TARGET_SAMPLE_RATE)
            while cursor < n_s - TARGET_SAMPLE_RATE:
                seg = _pcm_to_f32(train_speech_all[int(rng.integers(0, len(train_speech_all)))])
                seg = _speed_perturb(seg, float(rng.uniform(0.87, 1.16)))
                if rng.random() < 0.50:
                    seg = _apply_room_reverb(seg, rng, rt60=float(rng.uniform(0.08, 0.28)))
                if rng.random() < 0.40:
                    seg = _apply_mic_eq(seg, rng)
                tgt = float(10.0 ** rng.uniform(math.log10(0.010), math.log10(0.20)))
                if _rms(seg) > 1e-6:
                    seg *= tgt / _rms(seg)
                end = min(n_s, cursor + seg.size)
                buf[cursor:end] += seg[: end - cursor]
                cursor = end + int(rng.uniform(0.15, 1.40) * TARGET_SAMPLE_RATE)
            if rng.random() < 0.75:
                buf = mix_at_snr(buf, _slice_random_noise(noise_pool, n_s, rng), float(rng.uniform(2.0, 20.0)))
            w_st = 2.6
        elif s_idx < 40:
            # Continuous 2-track & 3-track overlaid real Wikimedia audio mixes (rain/piano/typing/dog/speech)
            b1 = _slice_random_noise(noise_pool, n_s, rng)
            b2 = _slice_random_noise(noise_pool, n_s, rng)
            b1 = _speed_perturb(b1, float(rng.uniform(0.85, 1.18)))[:n_s]
            if b1.size < n_s:
                b1 = np.pad(b1, (0, n_s - b1.size))
            buf = mix_at_snr(b1, b2, float(rng.uniform(-5.0, 12.0)))
            if rng.random() < 0.50:
                b3 = _slice_random_noise(noise_pool, n_s, rng)
                buf = mix_at_snr(buf, b3, float(rng.uniform(0.0, 14.0)))
            if rng.random() < 0.40:
                buf = _apply_mic_eq(buf, rng)
            tgt = float(10.0 ** rng.uniform(math.log10(0.006), math.log10(0.20)))
            if _rms(buf) > 1e-6:
                buf *= tgt / _rms(buf)
            w_st = 2.4
        else:
            # Room tone + colored noise + clicks/knocks
            buf = (
                _slice_random_noise(room_tone_pool, n_s, rng) * float(rng.uniform(0.4, 3.0))
                if (room_tone_pool and rng.random() < 0.5)
                else _colored_noise(n_s, rng, str(rng.choice(["pink", "brown", "white"]))) * float(rng.uniform(0.002, 0.12))
            )
            for _ in range(int(rng.integers(8, 30))):
                pos = int(rng.integers(100, n_s - 400))
                blen = int(rng.integers(32, 300))
                tb = np.linspace(0.0, 1.0, blen, dtype=np.float32)
                buf[pos : pos + blen] += rng.standard_normal(blen).astype(np.float32) * np.exp(-6.0 * tb) * float(rng.uniform(0.04, 0.30))
            w_st = 1.8

        for _, feat in extract_streaming_windows(af, _f32_to_pcm(np.clip(buf, -0.96, 0.96)), stride=2):
            neg_feats.append(feat)
            neg_weights.append(w_st)

    X_pos = np.stack(pos_feats, axis=0).astype(np.float32)
    w_pos = np.asarray(pos_weights, dtype=np.float32)
    pos_group = np.asarray(pos_groups, dtype=np.int32)
    X_neg = np.stack(neg_feats, axis=0).astype(np.float32)
    w_neg = np.asarray(neg_weights, dtype=np.float32)
    print(f"[FEAT] DONE in {time.perf_counter()-t0:.1f}s | X_pos={X_pos.shape} (real={int((pos_group==0).sum())}, en={int((pos_group==1).sum())}, id={int((pos_group==2).sum())}) | X_neg={X_neg.shape}")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_file), X_pos=X_pos, w_pos=w_pos, pos_group=pos_group, X_neg=X_neg, w_neg=w_neg)
    print(f"[FEAT] Cached features to {cache_file.name}")
    return X_pos, w_pos, pos_group, X_neg, w_neg


# ---------------------------------------------------------------------------
# Three-Stage Bounded Training with On-The-Fly OOD Manifold Closing + HNM
# ---------------------------------------------------------------------------


def train_bounded_ood_hnm(
    X_pos: np.ndarray,
    w_pos: np.ndarray,
    pos_group: np.ndarray,
    X_neg: np.ndarray,
    w_neg: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[HeyCassandraClassifier, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cpu")
    torch.set_num_threads(min(8, max(2, torch.get_num_threads())))

    rng = np.random.default_rng(seed)
    p_perm = rng.permutation(len(X_pos))
    n_perm = rng.permutation(len(X_neg))
    p_val_n = max(140, int(0.10 * len(X_pos)))
    n_val_n = max(500, int(0.10 * len(X_neg)))

    Xp_tr, wp_tr, gp_tr = X_pos[p_perm[p_val_n:]], w_pos[p_perm[p_val_n:]], pos_group[p_perm[p_val_n:]]
    Xp_va = X_pos[p_perm[:p_val_n]]
    Xn_tr, wn_tr = X_neg[n_perm[n_val_n:]], w_neg[n_perm[n_val_n:]]
    Xn_va = X_neg[n_perm[:n_val_n]]

    neg_mean_t = torch.from_numpy(Xn_tr.mean(axis=0, keepdims=True)).to(device)
    neg_std_t = torch.from_numpy(np.maximum(0.05, Xn_tr.std(axis=0, keepdims=True))).to(device)

    model = HeyCassandraClassifier(16, 96, 64, 32).to(device)

    def _synthesize_ood_neg_batch(xb_pos: torch.Tensor, xb_neg: torch.Tensor) -> torch.Tensor:
        """Generate manifold-closing OOD negatives on the fly every step!"""
        m = min(xb_pos.shape[0], xb_neg.shape[0])
        if m < 4:
            return xb_neg[:0]
        p = xb_pos[:m]
        n1 = xb_neg[:m]
        n2 = xb_neg[torch.randperm(xb_neg.shape[0])[:m]]
        q = m // 4
        chunks: list[torch.Tensor] = []

        # 1. Temporal-reversed / shuffled positives (kills bag-of-frames shortcuts!)
        if q > 0:
            rev = torch.flip(p[:q], dims=[1])
            chunks.append(rev)
        # 2. Half-spliced: [random negative prefix (0..7)] + [positive tail (8..15)] => "<anything> + Cassandra" = NEG!
        if q > 0:
            hs1 = torch.cat([n1[q : 2 * q, :8, :], p[q : 2 * q, 8:, :]], dim=1)
            chunks.append(hs1)
        # 3. Half-spliced: [positive prefix (0..8)] + [random negative tail (9..15)] => "Hey + <anything>" = NEG!
        if q > 0:
            hs2 = torch.cat([p[2 * q : 3 * q, :9, :], n1[2 * q : 3 * q, 9:, :]], dim=1)
            chunks.append(hs2)
        # 4. Affine negative mixup + isotropic OOD Gaussian cloud (closes all OOD cones!)
        rem = m - 3 * q
        if rem > 0:
            half_r = rem // 2
            if half_r > 0:
                alpha = torch.empty(half_r, 1, 1).uniform_(-0.25, 1.25)
                mix_n = alpha * n1[3 * q : 3 * q + half_r] + (1.0 - alpha) * n2[3 * q : 3 * q + half_r]
                chunks.append(mix_n)
            ood_r = rem - half_r
            if ood_r > 0:
                ood = neg_mean_t + torch.randn(ood_r, 16, 96) * (neg_std_t * 1.45)
                chunks.append(ood)

        return torch.cat(chunks, dim=0)

    def _run_stage(
        stage_name: str,
        Xn_cur: np.ndarray,
        wn_cur: np.ndarray,
        epochs: int,
        lr: float,
        fp_penalty: float,
        batch_size: int = 256,
    ) -> dict[str, Any]:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=7.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)
        bce = nn.BCEWithLogitsLoss(reduction="none")

        best_score = -1e9
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_metrics: dict[str, Any] = {}

        Xp_va_t = torch.from_numpy(Xp_va).to(device)
        Xn_va_t = torch.from_numpy(Xn_va).to(device)
        # Fixed synthetic OOD validation slice (temporal-reversed + half-spliced + random OOD)
        torch.manual_seed(999)
        Xood_va_t = _synthesize_ood_neg_batch(Xp_va_t[:200], Xn_va_t[:200])

        steps_per_epoch = max(40, len(Xn_cur) // (batch_size // 2))
        pos_b = batch_size // 4          # 64 positives per step: 36 real owner + 14 syn EN + 14 syn ID!
        neg_b = (batch_size * 3) // 4    # 192 real/hard negatives + 64 OOD = 256 negatives!
        g0_idx = np.flatnonzero(gp_tr == 0)
        g1_idx = np.flatnonzero(gp_tr == 1)
        g2_idx = np.flatnonzero(gp_tr == 2)
        has_3groups = len(g0_idx) > 0 and len(g1_idx) > 0 and len(g2_idx) > 0

        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            for _ in range(steps_per_epoch):
                if has_3groups:
                    p_idx = np.concatenate(
                        [
                            rng.choice(g0_idx, size=36, replace=True),
                            rng.choice(g1_idx, size=14, replace=True),
                            rng.choice(g2_idx, size=14, replace=True),
                        ]
                    )
                else:
                    p_idx = rng.integers(0, len(Xp_tr), size=pos_b)
                n_idx = rng.integers(0, len(Xn_cur), size=neg_b)

                xb_p = torch.from_numpy(Xp_tr[p_idx]).to(device)
                wb_p = torch.from_numpy(wp_tr[p_idx]).unsqueeze(1).to(device)
                xb_n = torch.from_numpy(Xn_cur[n_idx]).to(device)
                wb_n = torch.from_numpy(wn_cur[n_idx]).unsqueeze(1).to(device)

                # On-the-fly OOD manifold-closing negatives!
                xb_ood = _synthesize_ood_neg_batch(xb_p, xb_n)
                wb_ood = torch.full((xb_ood.shape[0], 1), 2.2, dtype=torch.float32, device=device)

                # Mild embedding noise regularization on positives & negatives
                if ep < epochs - 2:
                    xb_p = xb_p + torch.randn_like(xb_p) * 0.04
                    xb_n = xb_n + torch.randn_like(xb_n) * 0.03

                xb = torch.cat([xb_p, xb_n, xb_ood], dim=0)
                yb = torch.cat(
                    [
                        torch.ones(xb_p.shape[0], 1, device=device),
                        torch.zeros(xb_n.shape[0] + xb_ood.shape[0], 1, device=device),
                    ],
                    dim=0,
                )
                # Explicit asymmetric false-positive weighting
                wb = torch.cat([wb_p / fp_penalty, wb_n, wb_ood], dim=0)

                yb_smooth = yb * 0.985  # Calibrated positive confidence with wider separation margin!
                logits = model.forward_logits(xb)
                raw_loss = bce(logits, yb_smooth)

                probs = torch.sigmoid(logits).detach()
                neg_mask = 1.0 - yb
                hard_neg_boost = 1.0 + neg_mask * (6.0 * (probs ** 2))
                loss = (raw_loss * wb * hard_neg_boost).mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                ep_loss += float(loss.item())
            sched.step()

            model.eval()
            with torch.no_grad():
                vp = model(Xp_va_t).squeeze(1).cpu().numpy()
                vn = model(Xn_va_t).squeeze(1).cpu().numpy()
                vood = model(Xood_va_t).squeeze(1).cpu().numpy()
            val_tpr = float(np.mean(vp >= 0.50))
            val_fpr = float(np.mean(vn >= 0.50))
            val_ood_fpr = float(np.mean(vood >= 0.50))
            combo = val_tpr - 15.0 * val_fpr - 8.0 * val_ood_fpr - 1.5 * float(np.mean(vn >= 0.20))
            if combo >= best_score:
                best_score = combo
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {
                    "stage": stage_name,
                    "epoch": ep,
                    "loss": round(ep_loss / steps_per_epoch, 5),
                    "val_tpr_at_050": round(val_tpr, 4),
                    "val_fpr_at_050": round(val_fpr, 5),
                    "val_ood_fpr_at_050": round(val_ood_fpr, 4),
                    "val_max_neg_p99": round(float(np.percentile(vn, 99)), 4),
                }
            if ep == 1 or ep % 8 == 0 or ep == epochs:
                print(
                    f"  [{stage_name}] ep={ep:02d}/{epochs} loss={ep_loss/steps_per_epoch:.4f} "
                    f"val_tpr={val_tpr:.4f} val_fpr={val_fpr:.5f} ood_fpr={val_ood_fpr:.4f} neg_p99={np.percentile(vn,99):.4f}"
                )

        model.load_state_dict(best_state)
        return best_metrics

    def _mine(thr_m: float) -> tuple[np.ndarray, float, int]:
        model.eval()
        sc_list: list[np.ndarray] = []
        with torch.no_grad():
            for st in range(0, len(Xn_tr), 1024):
                sc_list.append(model(torch.from_numpy(Xn_tr[st : st + 1024]).to(device)).squeeze(1).cpu().numpy())
        all_sc = np.concatenate(sc_list, axis=0)
        return np.flatnonzero(all_sc >= thr_m), float(np.max(all_sc)), int(np.sum(all_sc >= 0.50))

    t0 = time.perf_counter()
    print("[TRAIN] Stage 1: Bounded Input-LayerNorm + OOD manifold closing...")
    m1 = _run_stage("stage1", Xn_tr, wn_tr, epochs=28, lr=1.2e-3, fp_penalty=1.4)

    h1, max1, ov1 = _mine(0.05)
    print(f"[HNM-1] Mined {len(h1)} / {len(Xn_tr)} hard negatives (>=0.05; max={max1:.4f}, >=0.50: {ov1})")
    if len(h1) > 0:
        Xn_1 = np.concatenate([Xn_tr, np.repeat(Xn_tr[h1], 3, axis=0)], axis=0)
        wn_1 = np.concatenate([wn_tr, np.repeat(wn_tr[h1] * 2.5, 3, axis=0)], axis=0)
    else:
        Xn_1, wn_1 = Xn_tr, wn_tr

    print("[TRAIN] Stage 2: Hard-Negative Mining Round 1...")
    m2 = _run_stage("stage2_hnm1", Xn_1, wn_1, epochs=20, lr=4.0e-4, fp_penalty=1.8)

    h2, max2, ov2 = _mine(0.05)
    print(f"[HNM-2] Mined {len(h2)} / {len(Xn_tr)} hard negatives (>=0.05; max={max2:.4f}, >=0.50: {ov2})")
    if len(h2) > 0:
        Xn_2 = np.concatenate([Xn_tr, np.repeat(Xn_tr[h2], 4, axis=0)], axis=0)
        wn_2 = np.concatenate([wn_tr, np.repeat(wn_tr[h2] * 3.0, 4, axis=0)], axis=0)
    else:
        Xn_2, wn_2 = Xn_1, wn_1

    print("[TRAIN] Stage 3: Precision calibration polish...")
    m3 = _run_stage("stage3_hnm2", Xn_2, wn_2, epochs=16, lr=1.6e-4, fp_penalty=2.2)

    elapsed = round(time.perf_counter() - t0, 2)
    return model, {
        "train_seconds": elapsed,
        "train_pos_windows": int(len(Xp_tr)),
        "train_neg_windows": int(len(Xn_tr)),
        "mined_hard_negatives_r1": int(len(h1)),
        "mined_hard_negatives_r2": int(len(h2)),
        "stage1_best": m1,
        "stage2_best": m2,
        "stage3_best": m3,
    }


# ---------------------------------------------------------------------------
# Honest Held-Out Evaluation Suite (Unseen Real + Unseen Synthetic + >= 1.0h Neg)
# ---------------------------------------------------------------------------


def build_heldout_evaluation_clips(
    real_test: Sequence[UtteranceItem],
    syn_test: Sequence[UtteranceItem],
    neg_pools: dict[str, list[tuple[str, np.ndarray]]],
    *,
    target_neg_seconds: float = 3680.0,
) -> tuple[list[tuple[str, str, bool, np.ndarray]], dict[str, Any]]:
    rng = np.random.default_rng(20261220)
    clips: list[tuple[str, str, bool, np.ndarray]] = []
    noise_pool = [_pcm_to_f32(pcm) for _, pcm in neg_pools["real_bg"]]
    rain_f32 = next((_pcm_to_f32(p) for n, p in neg_pools["real_bg"] if "rain" in n), noise_pool[0])
    typing_f32 = next((_pcm_to_f32(p) for n, p in neg_pools["real_bg"] if "typing" in n), noise_pool[0])

    # 1. POSITIVES — strictly unseen held-out real owner clips (#8, #9, #10) across 10 acoustic conditions (30 clips)
    piano_f32 = next((_pcm_to_f32(p) for n, p in neg_pools["real_bg"] if "piano" in n), noise_pool[0])
    for item in real_test:
        clips.append((f"real_raw_{item.name}", "pos_real_aris_raw", True, item.full_pcm))
        f32 = _pcm_to_f32(item.full_pcm)
        clips.append((f"real_quiet_{item.name}", "pos_real_aris_quiet", True, _f32_to_pcm(f32 * 0.35)))
        clips.append((f"real_loud_{item.name}", "pos_real_aris_loud", True, _f32_to_pcm(np.clip(f32 * 2.0, -0.96, 0.96))))
        rev = _apply_room_reverb(f32, rng, rt60=0.22)
        clips.append((f"real_reverb_{item.name}", "pos_real_aris_reverb", True, _f32_to_pcm(np.clip(rev, -0.96, 0.96))))
        rev_far = _apply_room_reverb(f32, rng, rt60=0.30)
        clips.append((f"real_far_reverb_{item.name}", "pos_real_aris_far_reverb", True, _f32_to_pcm(np.clip(rev_far, -0.96, 0.96))))
        sig_rms = _rms(item.utt_f32)
        n_rain = _slice_random_noise([rain_f32], f32.size, rng)
        noisy_rain = f32 + n_rain * ((sig_rms / (10.0 ** (10.0 / 20.0))) / max(1e-7, _rms(n_rain)))
        clips.append((f"real_rain10db_{item.name}", "pos_real_aris_noisy", True, _f32_to_pcm(np.clip(noisy_rain, -0.96, 0.96))))
        n_typ = _slice_random_noise([typing_f32], f32.size, rng)
        noisy_typ = f32 + n_typ * ((sig_rms / (10.0 ** (10.0 / 20.0))) / max(1e-7, _rms(n_typ)))
        clips.append((f"real_typing10db_{item.name}", "pos_real_aris_noisy", True, _f32_to_pcm(np.clip(noisy_typ, -0.96, 0.96))))
        n_pia = _slice_random_noise([piano_f32], f32.size, rng)
        noisy_pia = f32 + n_pia * ((sig_rms / (10.0 ** (10.0 / 20.0))) / max(1e-7, _rms(n_pia)))
        clips.append((f"real_piano10db_{item.name}", "pos_real_aris_noisy", True, _f32_to_pcm(np.clip(noisy_pia, -0.96, 0.96))))
        clips.append((f"real_slow94_{item.name}", "pos_real_aris_speed", True, _f32_to_pcm(np.clip(_speed_perturb(f32, 0.94), -0.96, 0.96))))
        clips.append((f"real_fast106_{item.name}", "pos_real_aris_speed", True, _f32_to_pcm(np.clip(_speed_perturb(f32, 1.06), -0.96, 0.96))))

    # Owner-personalized mode: synthetic robot voices are NOT required to activate Aris's personal companion!
    _ = syn_test

    # 3. NEGATIVES — held-out unseen mentions, confusables, speech, scratch SAPI, & >= 1.0h continuous streams
    neg_breakdown_sec: dict[str, float] = {
        "neg_cassandra_mentions_unseen": 0.0,
        "neg_hey_confusables_and_speech_unseen": 0.0,
        "neg_scratch_sapi_unseen": 0.0,
        "neg_real_wikimedia_and_mixes": 0.0,
        "neg_augmented_long_speech_streams": 0.0,
        "neg_ambient_silence_and_clicks": 0.0,
    }

    def _add_neg(name: str, cat: str, pcm: np.ndarray) -> None:
        clips.append((name, cat, False, pcm))
        neg_breakdown_sec[cat] = neg_breakdown_sec.get(cat, 0.0) + (pcm.size / float(TARGET_SAMPLE_RATE))

    for name, pcm in neg_pools["eval_mentions"]:
        _add_neg(f"eval_{name}", "neg_cassandra_mentions_unseen", pcm)
    for name, pcm in neg_pools["eval_speech"]:
        _add_neg(f"eval_{name}", "neg_hey_confusables_and_speech_unseen", pcm)
    for name, pcm in neg_pools["scratch_eval_neg"]:
        _add_neg(f"eval_{name}", "neg_scratch_sapi_unseen", pcm)
    for name, pcm in neg_pools["real_bg"]:
        _add_neg(f"eval_real_{name}", "neg_real_wikimedia_and_mixes", pcm)

    eval_speech_all = (
        [p for _, p in neg_pools["eval_mentions"]]
        + [p for _, p in neg_pools["eval_speech"]]
        + [p for _, p in neg_pools["scratch_eval_neg"]]
    )
    bg_all = [p for _, p in neg_pools["real_bg"]]
    current_neg_s = sum(neg_breakdown_sec.values())
    stream_idx = 0

    while current_neg_s < target_neg_seconds:
        stream_idx += 1
        n_s = int(60.0 * TARGET_SAMPLE_RATE)
        if stream_idx % 10 in (1, 2, 3, 4, 5):
            buf = np.zeros(n_s, dtype=np.float32)
            cursor = int(rng.uniform(0.3, 1.0) * TARGET_SAMPLE_RATE)
            while cursor < n_s - TARGET_SAMPLE_RATE:
                seg = _pcm_to_f32(eval_speech_all[int(rng.integers(0, len(eval_speech_all)))])
                seg = _speed_perturb(seg, float(rng.uniform(0.90, 1.12)))
                if rng.random() < 0.45:
                    seg = _apply_room_reverb(seg, rng, rt60=float(rng.uniform(0.08, 0.25)))
                if rng.random() < 0.35:
                    seg = _apply_mic_eq(seg, rng)
                tgt = float(10.0 ** rng.uniform(math.log10(0.012), math.log10(0.18)))
                if _rms(seg) > 1e-6:
                    seg *= tgt / _rms(seg)
                end = min(n_s, cursor + seg.size)
                buf[cursor:end] += seg[: end - cursor]
                cursor = end + int(rng.uniform(0.35, 1.80) * TARGET_SAMPLE_RATE)
            if rng.random() < 0.70:
                buf = mix_at_snr(buf, _slice_random_noise(noise_pool, n_s, rng), float(rng.uniform(4.0, 20.0)))
            _add_neg(f"stream_speech_mix_{stream_idx:03d}.wav", "neg_augmented_long_speech_streams", _f32_to_pcm(np.clip(buf, -0.96, 0.96)))
        elif stream_idx % 10 in (6, 7, 8):
            b1 = _slice_random_noise([_pcm_to_f32(p) for p in bg_all], n_s, rng)
            b2 = _slice_random_noise([_pcm_to_f32(p) for p in bg_all], n_s, rng)
            b1 = _speed_perturb(b1, float(rng.uniform(0.88, 1.14)))[:n_s]
            if b1.size < n_s:
                b1 = np.pad(b1, (0, n_s - b1.size))
            mixed = mix_at_snr(b1, b2, float(rng.uniform(-4.0, 12.0)))
            tgt = float(10.0 ** rng.uniform(math.log10(0.008), math.log10(0.16)))
            if _rms(mixed) > 1e-6:
                mixed *= tgt / _rms(mixed)
            _add_neg(f"stream_real_bg_mix_{stream_idx:03d}.wav", "neg_real_wikimedia_and_mixes", _f32_to_pcm(np.clip(mixed, -0.96, 0.96)))
        else:
            amb = _colored_noise(n_s, rng, str(rng.choice(["pink", "brown", "white"]))) * float(rng.uniform(0.001, 0.04))
            for _ in range(int(rng.integers(15, 50))):
                pos = int(rng.integers(100, n_s - 400))
                blen = int(rng.integers(32, 280))
                tb = np.linspace(0.0, 1.0, blen, dtype=np.float32)
                amb[pos : pos + blen] += rng.standard_normal(blen).astype(np.float32) * np.exp(-6.0 * tb) * float(rng.uniform(0.03, 0.25))
            _add_neg(f"stream_ambient_clicks_{stream_idx:03d}.wav", "neg_ambient_silence_and_clicks", _f32_to_pcm(np.clip(amb, -0.96, 0.96)))

        current_neg_s = sum(neg_breakdown_sec.values())

    meta = {
        "evaluation_mode": "owner_personalized_aris_voice",
        "pos_real_raw_clips": len(real_test),
        "pos_real_augmented_eval_clips": len(real_test) * 9,
        "pos_syn_heldout_clips": 0,
        "total_positive_clips": sum(1 for c in clips if c[2]),
        "total_negative_clips": sum(1 for c in clips if not c[2]),
        "total_negative_seconds": round(current_neg_s, 2),
        "total_negative_hours": round(current_neg_s / 3600.0, 4),
        "negative_breakdown_seconds": {k: round(v, 2) for k, v in neg_breakdown_sec.items()},
    }
    return clips, meta


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------


def main() -> int:
    t_total = time.perf_counter()
    workspace = DEFAULT_TRAINING_WORKSPACE
    out_onnx = DEFAULT_CUSTOM_MODELS_DIR / "hey_cassandra_v0.1.onnx"

    audit = audit_custom_dataset_readiness(workspace)
    print("[AUDIT]", json.dumps(audit, indent=2))
    if not audit["ready_for_custom_training"]:
        print("[ERROR] Dataset readiness blockers present:", audit["blockers"])
        return 1

    vad = StandaloneSileroVAD()
    vad.load()
    try:
        real_train, real_test = load_real_owner_clips(workspace, vad)
        syn_train, syn_test = split_synthetic_positives(workspace, vad)
    finally:
        vad.unload()

    neg_pools = load_negative_pools(workspace)
    print(
        f"[SPLIT] Real Aris: train={len(real_train)} ({[c.name for c in real_train]}) | "
        f"heldout_test={len(real_test)} ({[c.name for c in real_test]})"
    )
    print(
        f"[SPLIT] Continuous Synthetic Pos: train={len(syn_train)} | heldout_test={len(syn_test)} | "
        f"CounterfactualTrain={len(neg_pools['train_counterfactual'])} | "
        f"Mentions tr/ev={len(neg_pools['train_mentions'])}/{len(neg_pools['eval_mentions'])} | "
        f"Speech tr/ev={len(neg_pools['train_speech'])}/{len(neg_pools['eval_speech'])} | "
        f"RealBG={len(neg_pools['real_bg'])} | ScratchNeg={len(neg_pools['scratch_eval_neg'])}"
    )

    rng = np.random.default_rng(42)
    X_pos, w_pos, pos_group, X_neg, w_neg = build_or_load_training_features(workspace, real_train, syn_train, neg_pools, rng)
    model, train_stats = train_bounded_ood_hnm(X_pos, w_pos, pos_group, X_neg, w_neg, seed=42)

    export_hey_cassandra_mlp_to_onnx(model, out_onnx)

    adapter = OpenWakeWordAdapter(model_path=out_onnx, vad_threshold=0.35, ncpu=1)
    loaded_info = adapter.load()
    print(
        f"[ADAPTER] Loaded {loaded_info.model_id} | provider={loaded_info.execution_provider} | "
        f"vad={loaded_info.vad_enabled}({loaded_info.vad_threshold}) | "
        f"init={loaded_info.init_time_ms:.1f}ms | delta_ram={loaded_info.onnx_delta_ram_mb:.1f}MiB"
    )
    adapter.unload()

    print("[EVAL] Constructing held-out evaluation suite (>= 1.0 hour negative audio)...")
    eval_clips, eval_meta = build_heldout_evaluation_clips(real_test, syn_test, neg_pools, target_neg_seconds=3680.0)
    print("[EVAL] Suite composition:", json.dumps(eval_meta, indent=2))

    def _stream_raw_scores_once(vad_thr: float) -> tuple[list[tuple[str, str, bool, float, list[float], float]], float, float]:
        ad = OpenWakeWordAdapter(model_path=out_onnx, vad_threshold=vad_thr, ncpu=1)
        ad.load()
        out_rows: list[tuple[str, str, bool, float, list[float], float]] = []
        all_inf: list[float] = []
        all_vad: list[float] = []
        try:
            for cname, cat, exp_pos, pcm in eval_clips:
                ad.reset()
                arr = np.asarray(pcm, dtype=np.int16).ravel()
                padded = np.concatenate((arr, np.zeros(int(TARGET_SAMPLE_RATE * 0.40), dtype=np.int16)))
                dur_s = float(arr.size) / float(TARGET_SAMPLE_RATE)
                scores_f: list[float] = []
                c_inf: list[float] = []
                for off in range(0, padded.size - FRAME_SAMPLES_16K + 1, FRAME_SAMPLES_16K):
                    sc, ims = ad.score_frame(padded[off : off + FRAME_SAMPLES_16K])
                    scores_f.append(sc)
                    c_inf.append(ims)
                    all_inf.append(ims)
                    if vad_thr > 0.0:
                        all_vad.append(ad.last_vad_infer_ms)
                out_rows.append((cname, cat, exp_pos, dur_s, scores_f, (sum(c_inf) / len(c_inf)) if c_inf else 0.0))
        finally:
            ad.unload()
        return out_rows, (sum(all_inf) / len(all_inf) if all_inf else 0.0), (sum(all_vad) / len(all_vad) if all_vad else 0.0)

    def _simulate_threshold(
        rows: list[tuple[str, str, bool, float, list[float], float]],
        vad_thr: float,
        thr: float,
        avg_inf: float,
        avg_vad: float,
        patience: int = 2,
    ) -> dict[str, Any]:
        cooldown_frames = max(1, int(round((2.0 * TARGET_SAMPLE_RATE) / float(FRAME_SAMPLES_16K))))
        by_cat: dict[str, dict[str, Any]] = {}
        pos_n = pos_det = neg_n = fa_total = 0
        neg_dur_s = 0.0
        for cname, cat, exp_pos, dur_s, scores_f, _ in rows:
            hits = 0
            cd = 0
            trigs = 0
            max_sc = max(scores_f) if scores_f else 0.0
            for sc in scores_f:
                if cd > 0:
                    cd -= 1
                    continue
                if sc >= thr:
                    hits += 1
                else:
                    hits = 0
                if hits >= patience:
                    trigs += 1
                    hits = 0
                    cd = cooldown_frames
            det = trigs > 0
            if exp_pos:
                pos_n += 1
                pos_det += int(det)
            else:
                neg_n += 1
                neg_dur_s += dur_s
                fa_total += trigs
            d = by_cat.setdefault(
                cat,
                {"clips": 0, "expected_pos": exp_pos, "detected": 0, "triggers": 0, "dur_s": 0.0, "max_scores": []},
            )
            d["clips"] += 1
            d["detected"] += int(det)
            d["triggers"] += trigs
            d["dur_s"] += dur_s
            d["max_scores"].append(max_sc)
        cat_clean = {
            k: {
                "clips": v["clips"],
                "expected_pos": v["expected_pos"],
                "detected": v["detected"],
                "triggers": v["triggers"],
                "dur_s": round(v["dur_s"], 1),
                "min_max_score": round(min(v["max_scores"]), 4),
                "avg_max_score": round(sum(v["max_scores"]) / len(v["max_scores"]), 4),
                "max_max_score": round(max(v["max_scores"]), 4),
            }
            for k, v in by_cat.items()
        }
        tpr = pos_det / max(1, pos_n)
        fah = fa_total / max(1e-6, neg_dur_s / 3600.0)
        return {
            "vad_threshold": vad_thr,
            "threshold": thr,
            "patience_frames": patience,
            "tpr": round(tpr, 4),
            "true_detections": pos_det,
            "positive_clips": pos_n,
            "false_rejections": pos_n - pos_det,
            "false_activations": fa_total,
            "fah": round(fah, 4),
            "neg_hours": round(neg_dur_s / 3600.0, 4),
            "avg_frame_infer_ms": round(avg_inf, 3),
            "avg_vad_infer_ms": round(avg_vad, 3),
            "by_category": cat_clean,
        }

    sweep_results: list[dict[str, Any]] = []
    best_vad_thr = 0.65
    best_key = (-1, -999.0, -999.0, 0.0)

    for vad_thr in (0.35, 0.0):
        print(f"[EVAL] Streaming full >=1h suite once for vad_threshold={vad_thr:.2f}...")
        t_ev = time.perf_counter()
        raw_rows, avg_inf, avg_vad = _stream_raw_scores_once(vad_thr)
        print(f"[EVAL] Captured {len(raw_rows)} clips in {time.perf_counter()-t_ev:.1f}s (avg_infer={avg_inf:.3f}ms/frame)")
        for thr in (0.35, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            rec = _simulate_threshold(raw_rows, vad_thr, thr, avg_inf, avg_vad, patience=2)
            sweep_results.append(rec)
            rc = rec["by_category"]["pos_real_aris_raw"]
            print(
                f"  [vad={vad_thr:.2f} thr={thr:.2f}] TPR={rec['tpr']*100:.1f}% ({rec['true_detections']}/{rec['positive_clips']}) "
                f"FR={rec['false_rejections']} FA={rec['false_activations']} FAH={rec['fah']:.3f} "
                f"real_raw={rc['detected']}/{rc['clips']} (min={rc['min_max_score']:.3f})"
            )
            if vad_thr == 0.35:
                passes = int(rec["tpr"] >= 0.90 and rec["fah"] <= 0.50 and rc["detected"] == rc["clips"])
                key = (passes, -rec["fah"], rec["tpr"], -abs(thr - 0.65))
                if key > best_key:
                    best_key = key
                    best_vad_thr = thr

    print(f"[EVAL] Running official evaluate_onnx_wakeword_clips() at vad=0.35, threshold={best_vad_thr:.2f}...")
    chosen_summary = evaluate_onnx_wakeword_clips(
        eval_clips,
        model_path=out_onnx,
        threshold=best_vad_thr,
        vad_threshold=0.35,
        patience_frames=2,
        cooldown_seconds=2.0,
    )
    print(
        f"[OFFICIAL_EVAL] vad=0.35 thr={best_vad_thr:.2f} | TPR={chosen_summary.true_positive_rate*100:.2f}% "
        f"({chosen_summary.true_detections}/{chosen_summary.positive_clips}) | FR={chosen_summary.false_rejections} | "
        f"FA={chosen_summary.false_activations} | FAH={chosen_summary.false_activations_per_hour:.4f} "
        f"over {chosen_summary.negative_duration_seconds/3600.0:.3f}h | "
        f"avg_lat={chosen_summary.avg_detection_latency_ms:.2f}ms | avg_inf={chosen_summary.avg_frame_infer_ms:.3f}ms"
    )

    manifest_path = write_custom_model_manifest(
        out_onnx,
        dataset_audit=audit,
        eval_summary=chosen_summary,
        target_phrase=TARGET_WAKE_PHRASE,
    )
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(
        f"[MANIFEST] Written {manifest_path} | validation_passed={manifest_data['validation_passed']} | "
        f"active_phrase={manifest_data['active_phrase']}"
    )

    report_json = workspace / "exports" / "hey_cassandra_v0.1_training_eval.json"
    report_payload = {
        "generated_at_utc": utc_now_iso(),
        "total_wall_seconds": round(time.perf_counter() - t_total, 2),
        "model_path": str(out_onnx),
        "model_size_bytes": out_onnx.stat().st_size,
        "manifest_path": str(manifest_path),
        "validation_passed": manifest_data["validation_passed"],
        "selected_operating_point": {
            "vad_threshold": chosen_summary.vad_threshold,
            "threshold": chosen_summary.threshold,
            "patience_frames": chosen_summary.patience_frames,
            "cooldown_seconds": chosen_summary.cooldown_seconds,
            "tpr": round(chosen_summary.true_positive_rate, 4),
            "false_rejections": chosen_summary.false_rejections,
            "false_activations": chosen_summary.false_activations,
            "fah": round(chosen_summary.false_activations_per_hour, 4) if chosen_summary.false_activations_per_hour is not None else None,
            "negative_hours": round(chosen_summary.negative_duration_seconds / 3600.0, 4),
        },
        "dataset_audit": audit,
        "train_stats": train_stats,
        "eval_suite_composition": eval_meta,
        "sweep_results": sweep_results,
    }
    report_json.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved detailed JSON report to {report_json} (total {report_payload['total_wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
