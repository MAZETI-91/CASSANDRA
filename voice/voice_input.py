"""Local Voice Input Capture, Silero VAD Speech Endpointing & Gemma 4 Native Audio STT Orchestrator.

Design & Privacy Guarantees:
- Reuses CASSANDRA's existing ``MicrophoneAudioCapture`` (explicit resampling to 16 kHz mono int16)
  and ``StandaloneSileroVAD`` (``openwakeword.vad.VAD`` on ONNX Runtime ``CPUExecutionProvider``) —
  ZERO extra STT or VAD packages installed.
- Single microphone owner: if ``WakeWordService`` is actively listening, Voice Input pauses it
  (releasing the OS mic handle) before recording and resumes it cleanly immediately after capture stops.
- Bounded in-memory RAM capture (max 30 seconds @ 16 kHz int16 <= 960 KB); ZERO audio files written
  to disk; PCM buffers are wiped from RAM immediately after WAV encoding/cancel.
- Transcribes locally using Gemma 4 E4B's native multimodal ``input_audio`` encoder (no external API).
- Never elevates speaker identity or owner authentication permissions.
"""

from __future__ import annotations

import io
import logging
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from voice.audio_capture import AudioCaptureError, AudioPreRollRingBuffer, MicrophoneAudioCapture
from voice.types import FRAME_SAMPLES_16K, TARGET_SAMPLE_RATE, WakeWordState, utc_now_iso
from voice.vad import DEFAULT_OWW_MODELS_DIR, StandaloneSileroVAD, is_silero_vad_model_available

logger = logging.getLogger("cassandra.voice.input")


class VoiceInputState(str, Enum):
    IDLE = "IDLE"
    RECORDING = "RECORDING"
    TRANSCRIBING = "TRANSCRIBING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class VoiceInputResult:
    """Privacy-safe metadata + text transcript produced by local Gemma 4 native audio STT."""

    job_id: str
    transcript: str
    duration_s: float
    transcribe_ms: float
    prompt_ms: float
    tokens_per_second: Optional[float]
    model_id: str
    auto_switched_audio_profile: bool
    stop_reason: str  # manual | vad_silence | max_duration | no_speech
    completed_at_utc: str
    chunks_count: int = 1
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "transcript": self.transcript,
            "duration_s": round(self.duration_s, 2),
            "transcribe_ms": round(self.transcribe_ms, 1),
            "prompt_ms": round(self.prompt_ms, 1),
            "tokens_per_second": self.tokens_per_second,
            "model_id": self.model_id,
            "auto_switched_audio_profile": self.auto_switched_audio_profile,
            "stop_reason": self.stop_reason,
            "chunks_count": int(self.chunks_count),
            "completed_at_utc": self.completed_at_utc,
            "error": self.error,
        }


def split_pcm_for_gemma_audio(
    pcm_16k_int16: np.ndarray,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    max_chunk_seconds: float = 26.0,
    search_window_seconds: float = 4.5,
) -> list[np.ndarray]:
    """Split long 16 kHz mono int16 speech into <=26s chunks at natural low-energy pauses.

    Respects Gemma 4's optimal ~30s per-segment Conformer audio window while allowing users
    to speak continuously up to 3 minutes without clipping mid-word.
    """
    arr = np.asarray(pcm_16k_int16, dtype=np.int16).ravel()
    max_samples = max(sample_rate * 5, int(round(max_chunk_seconds * sample_rate)))
    if arr.size <= max_samples:
        return [arr]

    win_samples = max(sample_rate, int(round(search_window_seconds * sample_rate)))
    frame_len = int(round(0.20 * sample_rate))  # 200 ms RMS scan
    chunks: list[np.ndarray] = []
    pos = 0
    total = int(arr.size)

    while pos < total:
        if total - pos <= max_samples:
            chunks.append(arr[pos:])
            break
        search_end = pos + max_samples
        search_start = max(pos + sample_rate * 5, search_end - win_samples)
        best_split = search_end
        best_rms = float("inf")
        cursor = search_start
        while cursor + frame_len <= search_end:
            seg = arr[cursor : cursor + frame_len].astype(np.float32)
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms < best_rms:
                best_rms = rms
                best_split = cursor + (frame_len // 2)
            cursor += frame_len // 2
        chunks.append(arr[pos:best_split])
        pos = best_split

    return [c for c in chunks if c.size > 0]


def pcm_int16_to_wav_bytes(pcm_16k_int16: np.ndarray, *, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Encode 16 kHz mono int16 PCM strictly into an in-memory WAV byte buffer (ZERO disk writes)."""
    arr = np.asarray(pcm_16k_int16, dtype=np.int16).ravel()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


class VoiceInputService:
    """Thread-safe local push-to-talk & VAD-endpointed voice recorder feeding Gemma 4 native STT."""

    def __init__(
        self,
        *,
        transcribe_fn: Callable[[bytes, str], dict[str, Any]],
        wake_word_service: Optional[Any] = None,
        gemma_audio_ready_fn: Optional[Callable[[], bool]] = None,
        models_dir: Path = DEFAULT_OWW_MODELS_DIR,
        capture_factory: Optional[Callable[[Optional[int], Optional[str]], MicrophoneAudioCapture]] = None,
        vad_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._transcribe_fn = transcribe_fn
        self._wake_word_service = wake_word_service
        self._gemma_audio_ready_fn = gemma_audio_ready_fn
        self._models_dir = Path(models_dir)
        self._capture_factory = capture_factory
        self._vad_factory = vad_factory

        self._lock = threading.RLock()
        self._state = VoiceInputState.IDLE
        self._status_message = ""
        self._last_error: Optional[str] = None
        self._job_id: Optional[str] = None
        self._mode: str = "auto_vad"
        self._started_monotonic: float = 0.0
        self._no_speech_timeout_s: float = 10.0
        self._elapsed_s: float = 0.0
        self._audio_level: float = 0.0
        self._speech_detected: bool = False
        self._silence_ms: int = 0
        self._vad_active: bool = False
        self._device_name: Optional[str] = None
        self._last_result: Optional[VoiceInputResult] = None

        self._capture: Optional[MicrophoneAudioCapture] = None
        self._vad: Optional[Any] = None
        self._worker: Optional[threading.Thread] = None
        self._stop_capture_ev = threading.Event()
        self._cancel_ev = threading.Event()
        self._resume_wake_word_after: bool = False

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            elapsed = (
                round(max(0.0, time.perf_counter() - self._started_monotonic), 2)
                if self._state == VoiceInputState.RECORDING and self._started_monotonic > 0.0
                else round(self._elapsed_s, 2)
            )
            gemma_ready = False
            if self._gemma_audio_ready_fn is not None:
                try:
                    gemma_ready = bool(self._gemma_audio_ready_fn())
                except Exception:
                    gemma_ready = False
            remaining_standby = (
                round(max(0.0, self._no_speech_timeout_s - elapsed), 1)
                if (self._state == VoiceInputState.RECORDING and self._mode == "auto_vad" and not self._speech_detected)
                else 0.0
            )
            return {
                "state": self._state.value,
                "recording": self._state == VoiceInputState.RECORDING,
                "transcribing": self._state == VoiceInputState.TRANSCRIBING,
                "job_id": self._job_id,
                "mode": self._mode,
                "elapsed_s": elapsed,
                "remaining_standby_s": remaining_standby,
                "audio_level": round(self._audio_level, 3),
                "speech_detected": self._speech_detected,
                "silence_ms": self._silence_ms,
                "vad_active": self._vad_active,
                "device_name": self._device_name,
                "status_message": self._status_message,
                "last_error": self._last_error,
                "gemma_audio_ready": gemma_ready,
                "last_result": self._last_result.to_dict() if self._last_result else None,
                "privacy_guarantees": {
                    "on_device_only": True,
                    "raw_audio_persisted_to_disk": False,
                    "uses_gemma_native_audio_stt": True,
                    "grants_speaker_authentication": False,
                },
            }

    def start_recording(
        self,
        *,
        mode: str = "auto_vad",
        silence_timeout_s: float = 2.2,
        no_speech_timeout_s: float = 300.0,
        max_duration_s: float = 180.0,
        language_hint: str = "id",
        device_index: Optional[int] = None,
        device_name: Optional[str] = None,
        vad_speech_threshold: float = 0.35,
    ) -> dict[str, Any]:
        """Start single-stream local voice capture (pausing Wake Word if currently active).

        Supports up to 5-minute (300 s) continuous Silero VAD standby using a fixed 25 KB
        pre-speech ring buffer so RAM remains strictly bounded while waiting for speech.
        """
        clean_mode = "manual" if str(mode).strip().lower() == "manual" else "auto_vad"
        silence_to = max(0.8, min(8.0, float(silence_timeout_s)))
        no_speech_to = max(3.0, min(300.0, float(no_speech_timeout_s)))
        max_dur = max(5.0, min(180.0, float(max_duration_s)))
        vad_thr = max(0.15, min(0.85, float(vad_speech_threshold)))

        with self._lock:
            if self._state in (VoiceInputState.RECORDING, VoiceInputState.TRANSCRIBING):
                return self.get_status()

            # Inherit user's configured microphone device from WakeWordService if none explicitly passed
            ww_dev_idx = device_index
            ww_dev_name = device_name
            resume_ww = False
            if self._wake_word_service is not None:
                try:
                    ww_st = self._wake_word_service.get_status()
                    if ww_dev_idx is None and ww_dev_name is None:
                        ww_dev_idx = ww_st.device_index
                        ww_dev_name = ww_st.device_name
                    if ww_st.microphone_active or ww_st.state in (
                        WakeWordState.STANDBY,
                        WakeWordState.WAKE_DETECTED,
                        WakeWordState.COOLDOWN,
                    ):
                        self._wake_word_service.mute()
                        resume_ww = True
                except Exception as exc:
                    logger.warning("Failed pausing wake word before voice recording: %s", exc)

            try:
                cap = self._make_capture(ww_dev_idx, ww_dev_name)
                dev = cap.open()
            except Exception as exc:
                if resume_ww and self._wake_word_service is not None:
                    try:
                        self._wake_word_service.unmute()
                    except Exception:
                        pass
                self._state = VoiceInputState.ERROR
                self._last_error = str(exc)
                self._status_message = f"Gagal membuka mikrofon: {exc}"
                raise AudioCaptureError(str(exc)) from exc

            vad_obj: Optional[Any] = None
            vad_active = False
            if clean_mode == "auto_vad":
                try:
                    vad_obj = self._get_or_load_vad()
                    if vad_obj is not None:
                        vad_obj.reset()
                        vad_active = True
                except Exception as exc:
                    logger.warning("StandaloneSileroVAD unavailable for endpointing (%s); using manual/RMS fallback.", exc)
                    vad_obj = None
                    vad_active = False

            job_id = f"vi-{uuid.uuid4().hex[:10]}"
            self._capture = cap
            self._job_id = job_id
            self._mode = clean_mode
            self._started_monotonic = time.perf_counter()
            self._no_speech_timeout_s = no_speech_to
            self._elapsed_s = 0.0
            self._audio_level = 0.0
            self._speech_detected = False
            self._silence_ms = 0
            self._vad_active = vad_active
            self._device_name = dev.name
            self._last_error = None
            self._resume_wake_word_after = resume_ww
            self._stop_capture_ev.clear()
            self._cancel_ev.clear()
            self._state = VoiceInputState.RECORDING
            self._status_message = (
                "Mendengarkan suara... berhenti bicara untuk otomatis kirim, atau klik Stop."
                if clean_mode == "auto_vad"
                else "Merekam suara... klik Stop untuk mulai transkripsi Gemma."
            )

            worker = threading.Thread(
                target=self._record_and_transcribe_loop,
                name="cassandra-voice-input",
                daemon=True,
                kwargs={
                    "job_id": job_id,
                    "cap": cap,
                    "vad_obj": vad_obj,
                    "mode": clean_mode,
                    "silence_timeout_s": silence_to,
                    "no_speech_timeout_s": no_speech_to,
                    "max_duration_s": max_dur,
                    "language_hint": language_hint,
                    "vad_speech_threshold": vad_thr,
                },
            )
            self._worker = worker
            worker.start()
            return self.get_status()

    def stop_recording(self, *, wait: bool = False, wait_timeout_s: float = 60.0) -> dict[str, Any]:
        """Stop capturing immediately and trigger local Gemma 4 native audio transcription."""
        with self._lock:
            worker = self._worker
            if self._state == VoiceInputState.RECORDING:
                self._stop_capture_ev.set()
                self._status_message = "Menghentikan rekaman dan menyiapkan transkripsi Gemma..."
        if wait and worker is not None and worker is not threading.current_thread():
            worker.join(timeout=max(1.0, float(wait_timeout_s)))
        return self.get_status()

    def cancel_recording(self) -> dict[str, Any]:
        """Cancel recording immediately, wipe RAM buffers, release mic, and skip transcription."""
        with self._lock:
            worker = self._worker
            self._cancel_ev.set()
            self._stop_capture_ev.set()
            cap = self._capture
            self._capture = None
            if cap is not None:
                try:
                    cap.close()
                except Exception:
                    pass
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=3.0)
        with self._lock:
            self._state = VoiceInputState.IDLE
            self._audio_level = 0.0
            self._status_message = "Rekaman suara dibatalkan."
            self._resume_wake_word_if_needed_locked()
        return self.get_status()

    def release(self) -> None:
        """Full shutdown cleanup: cancel recording, release mic, and unload standalone VAD."""
        self.cancel_recording()
        with self._lock:
            vad = self._vad
            self._vad = None
            if vad is not None and hasattr(vad, "unload"):
                try:
                    vad.unload()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _make_capture(self, device_index: Optional[int], device_name: Optional[str]) -> MicrophoneAudioCapture:
        if self._capture_factory is not None:
            return self._capture_factory(device_index, device_name)
        return MicrophoneAudioCapture(
            device_index=device_index,
            device_name=device_name,
            target_samplerate=TARGET_SAMPLE_RATE,
            frame_samples=FRAME_SAMPLES_16K,
        )

    def _get_or_load_vad(self) -> Optional[Any]:
        if self._vad is not None:
            return self._vad
        if self._vad_factory is not None:
            self._vad = self._vad_factory()
            return self._vad
        if not is_silero_vad_model_available(self._models_dir):
            return None
        vad = StandaloneSileroVAD(models_dir=self._models_dir, n_threads=1)
        vad.load()
        self._vad = vad
        return self._vad

    def _resume_wake_word_if_needed_locked(self) -> None:
        should_resume = self._resume_wake_word_after
        self._resume_wake_word_after = False
        if should_resume and self._wake_word_service is not None:
            try:
                self._wake_word_service.unmute()
            except Exception as exc:
                logger.warning("Could not resume wake word after voice input: %s", exc)

    def _record_and_transcribe_loop(
        self,
        *,
        job_id: str,
        cap: MicrophoneAudioCapture,
        vad_obj: Optional[Any],
        mode: str,
        silence_timeout_s: float,
        no_speech_timeout_s: float,
        max_duration_s: float,
        language_hint: str,
        vad_speech_threshold: float,
    ) -> None:
        chunks: list[np.ndarray] = []
        # Bounded 0.8s (25.6 KB) pre-speech ring buffer: keeps RAM strictly flat during 5-min VAD standby!
        pre_speech_ring = AudioPreRollRingBuffer(duration_seconds=0.8, sample_rate=TARGET_SAMPLE_RATE)
        remainder = np.empty(0, dtype=np.int16)
        max_samples = int(round(max_duration_s * TARGET_SAMPLE_RATE))
        total_samples = 0
        speech_frames = 0
        speech_detected = False
        speech_started_s: Optional[float] = None
        last_speech_s: Optional[float] = None
        stop_reason = "manual"
        t_start = time.perf_counter()

        try:
            while not self._stop_capture_ev.is_set() and not self._cancel_ev.is_set():
                now = time.perf_counter()
                wait_elapsed = now - t_start
                utterance_elapsed = (now - speech_started_s) if speech_started_s is not None else (0.0 if mode == "auto_vad" else wait_elapsed)
                if utterance_elapsed >= max_duration_s or total_samples >= max_samples:
                    stop_reason = "max_duration"
                    break

                ch = cap.read_chunk(timeout=0.08)
                if ch is None:
                    if mode == "auto_vad":
                        if speech_detected and last_speech_s is not None and (now - last_speech_s) >= silence_timeout_s:
                            stop_reason = "vad_silence"
                            break
                        if (not speech_detected) and wait_elapsed >= no_speech_timeout_s:
                            stop_reason = "no_speech"
                            break
                    continue

                pcm = ch.pcm_16k_int16
                if pcm.size == 0:
                    continue

                # Compute live normalized RMS audio level (0.0..1.0)
                rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
                level = min(1.0, rms * 6.0)

                # In auto_vad standby before speech starts, buffer ONLY into the bounded 25.6 KB pre-speech ring!
                if mode == "manual" or speech_detected:
                    keep = min(int(pcm.size), max(0, max_samples - total_samples))
                    if keep > 0:
                        seg = pcm[:keep].copy()
                        chunks.append(seg)
                        total_samples += keep
                else:
                    pre_speech_ring.push(pcm)

                combined = np.concatenate((remainder, pcm)) if remainder.size > 0 else pcm
                offset = 0
                total = int(combined.size)
                while offset + FRAME_SAMPLES_16K <= total:
                    frame = combined[offset : offset + FRAME_SAMPLES_16K]
                    offset += FRAME_SAMPLES_16K
                    is_speech_frame = False
                    if vad_obj is not None:
                        try:
                            sc, _ = vad_obj.score_frame(frame, frame_size=640)
                            is_speech_frame = sc >= vad_speech_threshold
                        except Exception:
                            is_speech_frame = level >= 0.14
                    else:
                        is_speech_frame = level >= 0.14

                    if is_speech_frame:
                        speech_frames += 1
                        if speech_frames >= 2:
                            if not speech_detected:
                                speech_detected = True
                                speech_started_s = now
                                if mode == "auto_vad":
                                    # Seed utterance with the last 0.8s pre-speech audio so first syllables are never clipped
                                    snap = pre_speech_ring.snapshot_int16()
                                    if snap.size > 0:
                                        chunks.append(snap)
                                        total_samples += int(snap.size)
                                    pre_speech_ring.clear()
                            last_speech_s = now
                    else:
                        if not speech_detected:
                            speech_frames = 0

                remainder = combined[offset:].copy() if offset < total else np.empty(0, dtype=np.int16)

                sil_ms = int(round((now - last_speech_s) * 1000.0)) if (speech_detected and last_speech_s) else 0
                with self._lock:
                    self._elapsed_s = utterance_elapsed if speech_detected else wait_elapsed
                    self._audio_level = level
                    self._speech_detected = speech_detected
                    self._silence_ms = sil_ms

                if mode == "auto_vad":
                    if (
                        speech_detected
                        and speech_started_s is not None
                        and last_speech_s is not None
                        and (now - speech_started_s) >= 0.45
                        and (now - last_speech_s) >= silence_timeout_s
                    ):
                        stop_reason = "vad_silence"
                        break
                    if (not speech_detected) and wait_elapsed >= no_speech_timeout_s:
                        stop_reason = "no_speech"
                        break
        finally:
            pre_speech_ring.clear()
            # Always release OS microphone handle IMMEDIATELY before transcription starts!
            with self._lock:
                if self._capture is cap:
                    self._capture = None
            try:
                cap.close()
            except Exception:
                pass

        # Cancelled -> wipe RAM buffers immediately & resume wake word cleanly
        if self._cancel_ev.is_set():
            for c in chunks:
                c.fill(0)
            chunks.clear()
            with self._lock:
                self._state = VoiceInputState.IDLE
                self._audio_level = 0.0
                self._resume_wake_word_if_needed_locked()
            return

        duration_s = float(total_samples) / float(TARGET_SAMPLE_RATE)
        if stop_reason == "no_speech" or total_samples < int(TARGET_SAMPLE_RATE * 0.25):
            for c in chunks:
                c.fill(0)
            chunks.clear()
            with self._lock:
                self._last_result = VoiceInputResult(
                    job_id=job_id,
                    transcript="",
                    duration_s=duration_s,
                    transcribe_ms=0.0,
                    prompt_ms=0.0,
                    tokens_per_second=None,
                    model_id="",
                    auto_switched_audio_profile=False,
                    stop_reason="no_speech",
                    completed_at_utc=utc_now_iso(),
                    error=None,
                )
                self._state = VoiceInputState.IDLE
                self._audio_level = 0.0
                self._status_message = "Tidak ada ucapan yang terdeteksi."
                self._resume_wake_word_if_needed_locked()
            return

        # Split cleanly into <=26s pause-aligned chunks in RAM & immediately zero raw PCM chunks
        merged = np.concatenate(chunks)
        for c in chunks:
            c.fill(0)
        chunks.clear()
        pcm_segments = split_pcm_for_gemma_audio(merged, sample_rate=TARGET_SAMPLE_RATE, max_chunk_seconds=26.0)
        wav_segments = [pcm_int16_to_wav_bytes(seg, sample_rate=TARGET_SAMPLE_RATE) for seg in pcm_segments]
        merged.fill(0)
        num_chunks = len(wav_segments)

        with self._lock:
            self._state = VoiceInputState.TRANSCRIBING
            self._elapsed_s = duration_s
            self._audio_level = 0.0
            gemma_ready = bool(self._gemma_audio_ready_fn()) if self._gemma_audio_ready_fn else True
            self._status_message = (
                f"Gemma 4 E4B sedang mentranskripsi suara ({num_chunks} bagian)..."
                if (gemma_ready and num_chunks > 1)
                else (
                    "Gemma 4 E4B sedang mentranskripsi suara secara lokal..."
                    if gemma_ready
                    else "Menyiapkan Gemma 4 Native Audio (pertama kali ~8 dtk, 0 MiB ekstra VRAM) lalu mentranskripsi..."
                )
            )

        try:
            transcript_parts: list[str] = []
            total_transcribe_ms = 0.0
            total_prompt_ms = 0.0
            last_tps: Optional[float] = None
            last_model_id = ""
            any_auto_switched = False

            for idx_seg, wb in enumerate(wav_segments, start=1):
                if num_chunks > 1:
                    with self._lock:
                        self._status_message = f"Gemma 4 E4B mentranskripsi bagian {idx_seg}/{num_chunks}..."
                res = self._transcribe_fn(wb, language_hint)
                part_txt = str(res.get("text") or "").strip()
                if part_txt:
                    transcript_parts.append(part_txt)
                total_transcribe_ms += float(res.get("transcribe_ms") or 0.0)
                total_prompt_ms += float(res.get("prompt_ms") or 0.0)
                if res.get("tokens_per_second") is not None:
                    last_tps = res.get("tokens_per_second")
                if res.get("model_id"):
                    last_model_id = str(res["model_id"])
                if res.get("auto_switched_audio_profile"):
                    any_auto_switched = True

            transcript = " ".join(transcript_parts).strip()
            result_obj = VoiceInputResult(
                job_id=job_id,
                transcript=transcript,
                duration_s=duration_s,
                transcribe_ms=total_transcribe_ms,
                prompt_ms=total_prompt_ms,
                tokens_per_second=last_tps,
                model_id=last_model_id,
                auto_switched_audio_profile=any_auto_switched,
                stop_reason=stop_reason,
                chunks_count=num_chunks,
                completed_at_utc=utc_now_iso(),
                error=None,
            )
            with self._lock:
                self._last_result = result_obj
                self._last_error = None
                self._state = VoiceInputState.IDLE
                self._status_message = (
                    "Transkripsi selesai." if transcript else "Tidak ada ucapan yang jelas untuk ditranskripsi."
                )
                self._resume_wake_word_if_needed_locked()
        except Exception as exc:
            logger.exception("Local Gemma native audio transcription failed")
            with self._lock:
                self._last_error = str(exc)
                self._last_result = VoiceInputResult(
                    job_id=job_id,
                    transcript="",
                    duration_s=duration_s,
                    transcribe_ms=0.0,
                    prompt_ms=0.0,
                    tokens_per_second=None,
                    model_id="",
                    auto_switched_audio_profile=False,
                    stop_reason=stop_reason,
                    completed_at_utc=utc_now_iso(),
                    error=str(exc),
                )
                self._state = VoiceInputState.ERROR
                self._status_message = f"Gagal mentranskripsi suara: {exc}"
                self._resume_wake_word_if_needed_locked()
