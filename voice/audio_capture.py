"""Single authoritative on-device microphone capture, explicit resampling, and bounded pre-roll buffer.

Design & Privacy guarantees (Voice V0.1 Sections 5, 8, 9):
- Opens at most ONE microphone stream per instance; never spawns duplicate capture streams.
- Explicitly checks device sample rate and resamples with ``scipy.signal.resample_poly``
  when the Windows microphone's native sample rate differs from 16,000 Hz (e.g., 48 kHz WASAPI
  or 44.1 kHz MME/DirectSound).
- Fixed-size bounded ring buffer for pre-roll audio (e.g. 1.0s @ 16 kHz int16 = 32 KB in RAM).
- ZERO disk persistence, ZERO raw audio logging, ZERO network transmission.
- Releases OS microphone handle immediately on stop/mute/close and zeroes in-memory buffers.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy.signal import resample_poly

from voice.types import (
    FRAME_SAMPLES_16K,
    TARGET_SAMPLE_RATE,
    AudioInputDevice,
)

logger = logging.getLogger("cassandra.voice.audio")


class AudioCaptureError(RuntimeError):
    """Raised when the microphone cannot be opened, enumerated, or read."""


@dataclass(frozen=True)
class CapturedAudioChunk:
    """One timestamped raw chunk produced by the input stream callback."""

    pcm_16k_int16: np.ndarray
    captured_monotonic_s: float
    overflowed: bool = False


def resample_to_16k_mono_int16(
    audio: np.ndarray,
    src_samplerate: int,
    *,
    target_samplerate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert any mono/multi-channel PCM array to 16 kHz mono ``int16`` explicitly."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.empty(0, dtype=np.int16)

    # Downmix multi-channel (N, C) -> mono float32 in [-1.0, 1.0]
    if arr.ndim == 2:
        if arr.dtype == np.int16:
            mono = arr.astype(np.float32).mean(axis=1) / 32768.0
        else:
            mono = arr.astype(np.float32).mean(axis=1)
    else:
        if arr.dtype == np.int16:
            mono = arr.astype(np.float32) / 32768.0
        else:
            mono = arr.astype(np.float32)

    src_sr = max(1, int(src_samplerate))
    dst_sr = max(1, int(target_samplerate))

    if src_sr != dst_sr:
        g = math.gcd(dst_sr, src_sr)
        up = dst_sr // g
        down = src_sr // g
        mono = resample_poly(mono, up, down).astype(np.float32, copy=False)

    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


class AudioPreRollRingBuffer:
    """Fixed-capacity in-memory ring buffer preserving recent 16 kHz mono int16 audio.

    Prevents cutting off the beginning of a user's next utterance after wake-word detection
    while guaranteeing strictly bounded RAM usage (never grows, never writes to disk).
    """

    def __init__(self, *, duration_seconds: float = 1.0, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
        self._sample_rate = max(1, int(sample_rate))
        self._capacity = max(FRAME_SAMPLES_16K, int(round(max(0.1, float(duration_seconds)) * self._sample_rate)))
        self._buf = np.zeros(self._capacity, dtype=np.int16)
        self._write_pos = 0
        self._filled = 0
        self._lock = threading.Lock()

    @property
    def capacity_samples(self) -> int:
        return self._capacity

    @property
    def capacity_bytes(self) -> int:
        return int(self._buf.nbytes)

    @property
    def filled_ms(self) -> int:
        with self._lock:
            return int(round((self._filled / float(self._sample_rate)) * 1000.0))

    def push(self, samples_int16: np.ndarray) -> None:
        arr = np.asarray(samples_int16, dtype=np.int16).ravel()
        n = int(arr.size)
        if n <= 0:
            return
        with self._lock:
            if n >= self._capacity:
                self._buf[:] = arr[-self._capacity :]
                self._write_pos = 0
                self._filled = self._capacity
                return
            end = self._write_pos + n
            if end <= self._capacity:
                self._buf[self._write_pos : end] = arr
            else:
                first = self._capacity - self._write_pos
                self._buf[self._write_pos :] = arr[:first]
                self._buf[: n - first] = arr[first:]
            self._write_pos = end % self._capacity
            self._filled = min(self._capacity, self._filled + n)

    def snapshot_int16(self) -> np.ndarray:
        """Return a contiguous chronological copy of buffered pre-roll samples (in-memory only)."""
        with self._lock:
            if self._filled == 0:
                return np.empty(0, dtype=np.int16)
            if self._filled < self._capacity:
                return self._buf[: self._filled].copy()
            return np.concatenate((self._buf[self._write_pos :], self._buf[: self._write_pos])).copy()

    def clear(self) -> None:
        """Zero out in-memory buffer immediately on stop, mute, or shutdown."""
        with self._lock:
            self._buf.fill(0)
            self._write_pos = 0
            self._filled = 0


def list_audio_input_devices(*, deduplicate_hostapis: bool = True) -> list[AudioInputDevice]:
    """Enumerate available local Windows audio input devices safely without opening any stream."""
    try:
        import sounddevice as sd
    except Exception as exc:
        logger.warning("Audio device enumeration unavailable (%s): %s", type(exc).__name__, exc)
        return []

    try:
        devices = sd.query_devices()
        default_in_idx: Optional[int] = None
        try:
            def_dev = sd.default.device
            if isinstance(def_dev, (list, tuple)) and len(def_dev) >= 1 and def_dev[0] is not None:
                default_in_idx = int(def_dev[0])
            elif isinstance(def_dev, int):
                default_in_idx = int(def_dev)
        except Exception:
            default_in_idx = None

        raw_list: list[AudioInputDevice] = []
        for idx, dev in enumerate(devices):
            max_in = int(dev.get("max_input_channels") or 0)
            if max_in <= 0:
                continue
            try:
                hostapi_name = str(sd.query_hostapis(dev["hostapi"])["name"])
            except Exception:
                hostapi_name = "Unknown"
            raw_list.append(
                AudioInputDevice(
                    index=idx,
                    name=str(dev.get("name") or f"Input #{idx}").strip(),
                    hostapi=hostapi_name,
                    max_input_channels=max_in,
                    default_samplerate=int(round(float(dev.get("default_samplerate") or 44100.0))),
                    is_default=(idx == default_in_idx),
                )
            )
        if not deduplicate_hostapis:
            return raw_list

        # Keep clean user-facing list: prefer WASAPI > DirectSound > MME for identical device names,
        # while always keeping the OS default index visible.
        host_priority = {"Windows WASAPI": 3, "Windows DirectSound": 2, "MME": 1}
        by_norm: dict[str, AudioInputDevice] = {}
        for item in raw_list:
            # Skip generic OS wrapper aliases if real hardware mics exist
            norm = item.name.lower().strip()
            if norm in ("microsoft sound mapper - input", "primary sound capture driver") and len(raw_list) > 2:
                continue
            prev = by_norm.get(norm)
            if prev is None:
                by_norm[norm] = item
            else:
                # Prefer default or higher-priority host API (WASAPI)
                if item.is_default or host_priority.get(item.hostapi, 0) > host_priority.get(prev.hostapi, 0):
                    by_norm[norm] = item
        result = list(by_norm.values()) if by_norm else raw_list
        if result and not any(d.is_default for d in result):
            # Mark first matching hardware device as default fallback when OS default was an MME alias
            first = result[0]
            result[0] = AudioInputDevice(
                index=first.index,
                name=first.name,
                hostapi=first.hostapi,
                max_input_channels=first.max_input_channels,
                default_samplerate=first.default_samplerate,
                is_default=True,
            )
        return result
    except Exception as exc:
        logger.warning("Failed to query audio input devices: %s", exc)
        return []


def resolve_input_device(
    device_index: Optional[int] = None,
    device_name: Optional[str] = None,
) -> AudioInputDevice:
    """Resolve the requested audio input device or OS default, raising AudioCaptureError if absent."""
    all_devs = list_audio_input_devices(deduplicate_hostapis=False)
    if not all_devs:
        raise AudioCaptureError("Tidak ada perangkat mikrofon input yang terdeteksi di sistem.")

    if device_index is not None:
        for d in all_devs:
            if d.index == int(device_index):
                return d

    if device_name:
        target_low = device_name.strip().lower()
        # Prefer WASAPI match when resolving by device name
        matches = [d for d in all_devs if target_low in d.name.lower()]
        if matches:
            matches.sort(key=lambda d: (0 if "WASAPI" in d.hostapi else 1, d.index))
            return matches[0]

    for d in all_devs:
        if d.is_default:
            return d
    return all_devs[0]


class MicrophoneAudioCapture:
    """Managed single-stream local microphone capture with explicit resampling to 16 kHz mono int16."""

    def __init__(
        self,
        *,
        device_index: Optional[int] = None,
        device_name: Optional[str] = None,
        target_samplerate: int = TARGET_SAMPLE_RATE,
        frame_samples: int = FRAME_SAMPLES_16K,
        max_queue_chunks: int = 32,
        stream_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._requested_device_index = device_index
        self._requested_device_name = device_name
        self._target_sr = int(target_samplerate)
        self._frame_samples = int(frame_samples)
        self._max_queue_chunks = max(8, int(max_queue_chunks))
        self._stream_factory = stream_factory

        self._queue: queue.Queue[CapturedAudioChunk] = queue.Queue(maxsize=self._max_queue_chunks)
        self._lock = threading.RLock()
        self._stream: Any = None
        self._active = False
        self._device: Optional[AudioInputDevice] = None
        self._native_sr: Optional[int] = None
        self._native_channels: int = 1
        self._dropped_chunks: int = 0
        self._overflow_count: int = 0

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def active_device(self) -> Optional[AudioInputDevice]:
        with self._lock:
            return self._device

    @property
    def native_samplerate(self) -> Optional[int]:
        with self._lock:
            return self._native_sr

    @property
    def dropped_chunks(self) -> int:
        with self._lock:
            return self._dropped_chunks

    @property
    def overflow_count(self) -> int:
        with self._lock:
            return self._overflow_count

    def open(self) -> AudioInputDevice:
        """Open a single PortAudio input stream with automatic native-rate fallback & explicit resampling."""
        with self._lock:
            if self._active and self._stream is not None and self._device is not None:
                return self._device

            if self._stream_factory is not None:
                # Injectable deterministic stream for automated tests
                dev = AudioInputDevice(
                    index=self._requested_device_index if self._requested_device_index is not None else 0,
                    name=self._requested_device_name or "Injected Test Microphone",
                    hostapi="TestAudio",
                    max_input_channels=1,
                    default_samplerate=self._target_sr,
                    is_default=True,
                )
                self._device = dev
                self._native_sr = self._target_sr
                self._native_channels = 1
                self._stream = self._stream_factory(callback=self._on_audio_callback)
                if hasattr(self._stream, "start"):
                    self._stream.start()
                self._active = True
                return dev

            try:
                import sounddevice as sd
            except Exception as exc:
                raise AudioCaptureError(f"Library sounddevice tidak tersedia: {exc}") from exc

            dev = resolve_input_device(self._requested_device_index, self._requested_device_name)

            # Determine safe open parameters: try 16 kHz mono ONLY if device explicitly accepts it,
            # otherwise open at native sample rate and resample explicitly with scipy.signal.resample_poly.
            candidates: list[tuple[int, int]] = []
            try:
                sd.check_input_settings(device=dev.index, samplerate=self._target_sr, channels=1, dtype="float32")
                candidates.append((self._target_sr, 1))
            except Exception:
                pass

            native_sr = max(8000, int(dev.default_samplerate or 48000))
            native_ch = 1 if dev.max_input_channels == 1 else min(2, dev.max_input_channels)
            for cand in ((native_sr, 1), (native_sr, native_ch), (48000, native_ch), (44100, native_ch)):
                if cand not in candidates and cand[1] <= dev.max_input_channels:
                    candidates.append(cand)

            last_exc: Optional[Exception] = None
            for sr, ch in candidates:
                blocksize = max(256, int(round(sr * (self._frame_samples / float(self._target_sr)))))
                try:
                    self._native_sr = sr
                    self._native_channels = ch
                    stream = sd.InputStream(
                        device=dev.index,
                        samplerate=sr,
                        channels=ch,
                        dtype="float32",
                        blocksize=blocksize,
                        callback=self._on_audio_callback,
                    )
                    stream.start()
                    self._stream = stream
                    self._device = dev
                    self._active = True
                    logger.info(
                        "Microphone opened | dev=%d name=%s hostapi=%s open_sr=%d ch=%d -> target_sr=%d",
                        dev.index,
                        dev.name,
                        dev.hostapi,
                        sr,
                        ch,
                        self._target_sr,
                    )
                    return dev
                except Exception as exc:
                    last_exc = exc
                    continue

            self._native_sr = None
            err_msg = str(last_exc) if last_exc else "Gagal membuka stream input mikrofon."
            if "permission" in err_msg.lower() or "access" in err_msg.lower() or "denied" in err_msg.lower():
                raise AudioCaptureError(
                    f"Izin akses mikrofon ditolak oleh Windows untuk '{dev.name}'. "
                    "Periksa Pengaturan Privasi Mikrofon Windows."
                ) from last_exc
            raise AudioCaptureError(
                f"Mikrofon '{dev.name}' tidak dapat dibuka ({err_msg})."
            ) from last_exc

    def _on_audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """Real-time PortAudio callback: never blocks, never writes to disk, bounded queue."""
        _ = frames, time_info
        ts = time.perf_counter()
        overflowed = bool(getattr(status, "input_overflow", False))
        if overflowed:
            self._overflow_count += 1
        try:
            sr = self._native_sr or self._target_sr
            pcm_16k = resample_to_16k_mono_int16(
                indata.copy(),
                src_samplerate=sr,
                target_samplerate=self._target_sr,
            )
            chunk = CapturedAudioChunk(
                pcm_16k_int16=pcm_16k,
                captured_monotonic_s=ts,
                overflowed=overflowed,
            )
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                # Drop oldest chunk cleanly so memory stays strictly bounded
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                self._dropped_chunks += 1
                try:
                    self._queue.put_nowait(chunk)
                except queue.Full:
                    pass
        except Exception:
            # Never crash audio callback thread
            pass

    def read_chunk(self, timeout: float = 0.12) -> Optional[CapturedAudioChunk]:
        try:
            return self._queue.get(timeout=max(0.01, float(timeout)))
        except queue.Empty:
            return None

    def close(self) -> None:
        """Stop stream, release OS microphone handle immediately, and wipe queued audio."""
        with self._lock:
            stream = self._stream
            self._stream = None
            self._active = False
            if stream is not None:
                try:
                    if hasattr(stream, "stop"):
                        stream.stop()
                except Exception:
                    pass
                try:
                    if hasattr(stream, "close"):
                        stream.close()
                except Exception:
                    pass
            # Drain & zero out queued chunks immediately
            while True:
                try:
                    ch = self._queue.get_nowait()
                    ch.pcm_16k_int16.fill(0)
                except queue.Empty:
                    break
                except Exception:
                    break
            logger.info("Microphone stream stopped and OS handle released.")
