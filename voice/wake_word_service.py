"""Wake Word State Machine, Dedicated Audio Worker, and Privacy-Safe Event Dispatcher.

Implements ``WakeWordEngine`` (Voice V0.1 Sections 3, 5, 6, 8, 9, 11):
- Explicit 6-state machine:
  ``DISABLED`` -> ``INITIALIZING`` -> ``STANDBY`` -> ``WAKE_DETECTED`` -> ``COOLDOWN`` -> ``STANDBY``
  (plus recoverable ``ERROR`` state on microphone/model failure).
- Default state at startup is ``DISABLED`` unless the user explicitly enabled Wake Word in settings.
- Single dedicated worker thread (never blocks Tauri UI or LLM inference).
- Bounded pre-roll audio ring buffer (zero disk writes, wiped on stop/mute/release).
- Duplicate trigger prevention via consecutive patience frames + buffer reset + cooldown.
- Next-stage handoff emits a clearly labeled ``voice_handoff_placeholder`` event (NO STT).
- NEVER grants speaker authentication or owner identity permissions on wake detection.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import psutil

from voice.audio_capture import (
    AudioCaptureError,
    AudioPreRollRingBuffer,
    MicrophoneAudioCapture,
    list_audio_input_devices,
)
from voice.types import (
    FRAME_SAMPLES_16K,
    PLACEHOLDER_MODEL_ID,
    PLACEHOLDER_WAKE_PHRASE,
    TARGET_SAMPLE_RATE,
    TARGET_WAKE_PHRASE,
    AudioInputDevice,
    WakeWordConfig,
    WakeWordEvent,
    WakeWordMetrics,
    WakeWordState,
    WakeWordStatus,
    utc_now_iso,
)
from voice.vad import is_silero_vad_model_available
from voice.wake_word_engine import (
    DEFAULT_CUSTOM_MODELS_DIR,
    DEFAULT_OWW_MODELS_DIR,
    LoadedWakeWordModelInfo,
    OpenWakeWordAdapter,
    WakeWordEngine,
    WakeWordModelAdapter,
    WakeWordModelError,
    resolve_wakeword_model_spec,
)

logger = logging.getLogger("cassandra.voice.service")


class WakeWordService(WakeWordEngine):
    """Thread-safe local wake-word runtime controller implementing ``WakeWordEngine``."""

    def __init__(
        self,
        *,
        config: Optional[WakeWordConfig] = None,
        models_dir: Path = DEFAULT_OWW_MODELS_DIR,
        custom_models_dir: Path = DEFAULT_CUSTOM_MODELS_DIR,
        adapter_factory: Optional[Callable[[WakeWordConfig], WakeWordModelAdapter]] = None,
        capture_factory: Optional[Callable[[WakeWordConfig], MicrophoneAudioCapture]] = None,
        on_config_persist: Optional[Callable[[WakeWordConfig], None]] = None,
        on_wake_callback: Optional[Callable[[WakeWordEvent], None]] = None,
    ) -> None:
        self._config = config if config is not None else WakeWordConfig()
        self._config.clamp_inplace()
        self._models_dir = Path(models_dir)
        self._custom_models_dir = Path(custom_models_dir)
        self._adapter_factory = adapter_factory
        self._capture_factory = capture_factory
        self._on_config_persist = on_config_persist
        self._on_wake_callback = on_wake_callback

        self._lock = threading.RLock()
        self._state = WakeWordState.DISABLED
        self._adapter: Optional[WakeWordModelAdapter] = None
        self._model_info: Optional[LoadedWakeWordModelInfo] = None
        self._capture: Optional[MicrophoneAudioCapture] = None
        self._pre_roll = AudioPreRollRingBuffer(
            duration_seconds=self._config.pre_roll_seconds,
            sample_rate=TARGET_SAMPLE_RATE,
        )

        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_error: Optional[str] = None
        self._wake_count: int = 0
        self._last_wake_event: Optional[WakeWordEvent] = None
        self._recent_events: deque[WakeWordEvent] = deque(maxlen=30)
        self._subscribers: list[queue.Queue[WakeWordEvent]] = []
        self._metrics = WakeWordMetrics(pre_roll_buffer_bytes=self._pre_roll.capacity_bytes)
        self._infer_ms_ema: float = 0.0
        self._vad_infer_ms_ema: float = 0.0
        self._capture_ms_ema: float = 0.0
        self._proc = psutil.Process()

        # Respect startup invariant: NEVER open microphone unless user explicitly enabled it.
        if self._config.enabled and not self._config.muted:
            try:
                self.start()
            except Exception as exc:
                logger.warning("Wake Word auto-start from persisted opt-in entered ERROR state: %s", exc)

    # ------------------------------------------------------------------
    # WakeWordEngine interface
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Load the configured local ONNX CPU model without opening the microphone."""
        with self._lock:
            if self._adapter is not None and self._model_info is not None:
                return
            self._set_state_locked(WakeWordState.INITIALIZING, "Memuat model wake-word ONNX (CPU)...")
            try:
                adapter = self._make_adapter(self._config)
                info = adapter.load()
                self._adapter = adapter
                self._model_info = info
                self._metrics.init_time_ms = info.init_time_ms
                self._metrics.onnx_delta_ram_mb = info.onnx_delta_ram_mb
                self._metrics.execution_provider = info.execution_provider
                self._metrics.vad_enabled = info.vad_enabled
                self._metrics.vad_execution_provider = info.vad_execution_provider
                self._last_error = None
            except Exception as exc:
                self._last_error = str(exc)
                self._set_state_locked(WakeWordState.ERROR, self._last_error, event_type="error")
                raise

    def start(self) -> None:
        """Initialize model (if needed), open single microphone stream, and enter STANDBY."""
        with self._lock:
            if self._state in (WakeWordState.STANDBY, WakeWordState.WAKE_DETECTED, WakeWordState.COOLDOWN):
                if self._worker_thread is not None and self._worker_thread.is_alive():
                    return

            self._last_error = None
            self._config.enabled = True
            self._config.muted = False
            self._set_state_locked(WakeWordState.INITIALIZING, "Menyiapkan mikrofon dan model wake-word...")

            try:
                if self._adapter is None or self._model_info is None:
                    adapter = self._make_adapter(self._config)
                    info = adapter.load()
                    self._adapter = adapter
                    self._model_info = info
                    self._metrics.init_time_ms = info.init_time_ms
                    self._metrics.onnx_delta_ram_mb = info.onnx_delta_ram_mb
                    self._metrics.execution_provider = info.execution_provider
                    self._metrics.vad_enabled = info.vad_enabled
                    self._metrics.vad_execution_provider = info.vad_execution_provider
                else:
                    self._adapter.reset()

                # Recreate pre-roll buffer cleanly matching current config
                self._pre_roll = AudioPreRollRingBuffer(
                    duration_seconds=self._config.pre_roll_seconds,
                    sample_rate=TARGET_SAMPLE_RATE,
                )
                self._metrics.pre_roll_buffer_bytes = self._pre_roll.capacity_bytes

                capture = self._make_capture(self._config)
                dev = capture.open()
                self._capture = capture
                self._config.device_index = dev.index
                self._config.device_name = dev.name

                self._stop_event.clear()
                worker = threading.Thread(
                    target=self._worker_loop,
                    name="cassandra-wakeword-worker",
                    daemon=True,
                )
                self._worker_thread = worker
                self._set_state_locked(WakeWordState.STANDBY, "Siaga mendengarkan wake phrase secara lokal.")
                worker.start()
                self._persist_config_safe()
            except (WakeWordModelError, AudioCaptureError, Exception) as exc:
                self._stop_capture_only_locked()
                self._last_error = str(exc)
                self._set_state_locked(WakeWordState.ERROR, self._last_error, event_type="error")
                raise

    def stop(self) -> None:
        """Stop microphone capture immediately and enter DISABLED (keeps model cached for fast re-enable)."""
        self._stop_worker_and_capture(mark_disabled_in_config=True, mark_muted=False)

    def mute(self) -> None:
        """Immediately mute & release microphone stream while preserving enabled opt-in preference."""
        self._stop_worker_and_capture(mark_disabled_in_config=False, mark_muted=True)

    def unmute(self) -> None:
        """Resume microphone listening when Wake Word was muted."""
        with self._lock:
            self._config.muted = False
            if not self._config.enabled:
                self._config.enabled = True
        self.start()

    def set_threshold(self, threshold: float) -> None:
        with self._lock:
            self._config.threshold = float(threshold)
            self._config.clamp_inplace()
            self._persist_config_safe()

    def get_state(self) -> WakeWordState:
        with self._lock:
            return self._state

    def release(self) -> None:
        """Full shutdown cleanup: stop worker, release mic, zero ring buffer, unload ONNX sessions."""
        self._stop_worker_and_capture(mark_disabled_in_config=False, mark_muted=False, clear_error=False)
        with self._lock:
            adapter = self._adapter
            self._adapter = None
            self._model_info = None
            if adapter is not None:
                try:
                    adapter.unload()
                except Exception:
                    pass
            self._pre_roll.clear()
            self._metrics.onnx_delta_ram_mb = 0.0
            self._state = WakeWordState.DISABLED
        logger.info("WakeWordService fully released (microphone closed & ONNX models unloaded).")

    # ------------------------------------------------------------------
    # Configuration, Device Enumeration, Status & Event Subscription
    # ------------------------------------------------------------------

    def list_devices(self) -> list[AudioInputDevice]:
        return list_audio_input_devices(deduplicate_hostapis=True)

    def update_config(
        self,
        *,
        enabled: Optional[bool] = None,
        muted: Optional[bool] = None,
        threshold: Optional[float] = None,
        vad_threshold: Optional[float] = None,
        cooldown_seconds: Optional[float] = None,
        device_index: Optional[int] = None,
        device_name: Optional[str] = None,
        use_default_device: bool = False,
        model_id: Optional[str] = None,
        model_path: Optional[str] = None,
        patience_frames: Optional[int] = None,
    ) -> WakeWordStatus:
        """Update settings safely, restarting stream/model only if device, model, or VAD ON/OFF state changed."""
        need_model_reload = False
        need_stream_restart = False
        was_running = False

        with self._lock:
            was_running = self._state in (
                WakeWordState.STANDBY,
                WakeWordState.WAKE_DETECTED,
                WakeWordState.COOLDOWN,
            )
            if threshold is not None:
                self._config.threshold = float(threshold)
            if vad_threshold is not None:
                prev_vad_on = self._config.vad_threshold > 0.0
                self._config.vad_threshold = float(vad_threshold)
                self._config.clamp_inplace()
                now_vad_on = self._config.vad_threshold > 0.0
                if prev_vad_on != now_vad_on:
                    need_model_reload = True
                elif self._adapter is not None and hasattr(self._adapter, "set_vad_threshold"):
                    if not self._adapter.set_vad_threshold(self._config.vad_threshold):
                        need_model_reload = True
            if cooldown_seconds is not None:
                self._config.cooldown_seconds = float(cooldown_seconds)
            if patience_frames is not None:
                self._config.patience_frames = int(patience_frames)
            if use_default_device:
                if self._config.device_index is not None or self._config.device_name is not None:
                    need_stream_restart = True
                self._config.device_index = None
                self._config.device_name = None
            else:
                if device_index is not None and device_index != self._config.device_index:
                    self._config.device_index = int(device_index)
                    self._config.device_name = device_name
                    need_stream_restart = True
                elif device_name is not None and device_name != self._config.device_name:
                    self._config.device_name = device_name
                    need_stream_restart = True
            if model_id is not None and model_id != self._config.model_id:
                self._config.model_id = str(model_id).strip() or PLACEHOLDER_MODEL_ID
                need_model_reload = True
            if model_path is not None and model_path != self._config.model_path:
                self._config.model_path = str(model_path).strip() or None
                need_model_reload = True
            self._config.clamp_inplace()
            self._persist_config_safe()

        if enabled is False:
            self.stop()
            return self.get_status()

        if muted is True:
            self.mute()
            return self.get_status()

        if need_model_reload:
            self.release()

        if enabled is True or (muted is False and self._config.enabled) or (was_running and (need_stream_restart or need_model_reload)):
            if was_running and need_stream_restart and not need_model_reload:
                self._stop_worker_and_capture(mark_disabled_in_config=False, mark_muted=False)
            self.start()

        return self.get_status()

    def get_status(self) -> WakeWordStatus:
        with self._lock:
            spec = (
                {
                    "model_id": self._model_info.model_id,
                    "active_phrase": self._model_info.active_phrase,
                    "target_phrase": self._model_info.target_phrase,
                    "is_placeholder_model": self._model_info.is_placeholder_model,
                    "custom_model_validated": self._model_info.custom_model_validated,
                    "license": self._model_info.model_license,
                }
                if self._model_info is not None
                else resolve_wakeword_model_spec(
                    model_id=self._config.model_id,
                    model_path=self._config.model_path,
                    models_dir=self._models_dir,
                    custom_models_dir=self._custom_models_dir,
                )
            )
            cap = self._capture
            mic_active = bool(
                cap is not None
                and cap.is_active
                and self._state in (WakeWordState.STANDBY, WakeWordState.WAKE_DETECTED, WakeWordState.COOLDOWN)
            )
            dev = cap.active_device if cap is not None else None
            try:
                self._metrics.worker_rss_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
            except Exception:
                pass
            if cap is not None:
                self._metrics.dropped_frames = cap.dropped_chunks
                self._metrics.overflow_count = cap.overflow_count

            return WakeWordStatus(
                state=self._state,
                enabled=bool(self._config.enabled),
                muted=bool(self._config.muted),
                microphone_active=mic_active,
                device_index=dev.index if dev is not None else self._config.device_index,
                device_name=dev.name if dev is not None else self._config.device_name,
                native_samplerate=cap.native_samplerate if cap is not None else None,
                target_samplerate=TARGET_SAMPLE_RATE,
                frame_samples=FRAME_SAMPLES_16K,
                threshold=self._config.threshold,
                vad_threshold=self._config.vad_threshold,
                vad_enabled=bool(
                    self._model_info.vad_enabled
                    if self._model_info is not None
                    else (self._config.vad_threshold > 0.0)
                ),
                vad_model_available=is_silero_vad_model_available(self._models_dir),
                vad_role_note="wake_word_prediction_filter_only",
                cooldown_seconds=self._config.cooldown_seconds,
                model_id=spec["model_id"],
                active_phrase=spec["active_phrase"],
                target_phrase=spec["target_phrase"],
                is_placeholder_model=bool(spec["is_placeholder_model"]),
                custom_model_validated=bool(spec["custom_model_validated"]),
                model_license=spec["license"],
                last_error=self._last_error,
                wake_count=self._wake_count,
                last_wake_event=self._last_wake_event,
                metrics=WakeWordMetrics(**self._metrics.__dict__),
            )

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent_events)[-max(1, min(50, int(limit))) :]
        return [e.to_dict() for e in items]

    def subscribe(self) -> queue.Queue[WakeWordEvent]:
        q: queue.Queue[WakeWordEvent] = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[WakeWordEvent]) -> None:
        with self._lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    # ------------------------------------------------------------------
    # Internal Helpers & Dedicated Audio Worker Loop
    # ------------------------------------------------------------------

    def _make_adapter(self, cfg: WakeWordConfig) -> WakeWordModelAdapter:
        if self._adapter_factory is not None:
            return self._adapter_factory(cfg)
        return OpenWakeWordAdapter(
            model_id=cfg.model_id,
            model_path=cfg.model_path,
            models_dir=self._models_dir,
            custom_models_dir=self._custom_models_dir,
            vad_threshold=cfg.vad_threshold,
            ncpu=1,
        )

    def _make_capture(self, cfg: WakeWordConfig) -> MicrophoneAudioCapture:
        if self._capture_factory is not None:
            return self._capture_factory(cfg)
        return MicrophoneAudioCapture(
            device_index=cfg.device_index,
            device_name=cfg.device_name,
            target_samplerate=TARGET_SAMPLE_RATE,
            frame_samples=FRAME_SAMPLES_16K,
        )

    def _persist_config_safe(self) -> None:
        if self._on_config_persist is not None:
            try:
                self._on_config_persist(self._config)
            except Exception as exc:
                logger.debug("Wake Word config persist callback skipped safely: %s", exc)

    def _stop_capture_only_locked(self) -> None:
        cap = self._capture
        self._capture = None
        if cap is not None:
            try:
                cap.close()
            except Exception:
                pass
        self._pre_roll.clear()

    def _stop_worker_and_capture(
        self,
        *,
        mark_disabled_in_config: bool,
        mark_muted: bool,
        clear_error: bool = True,
    ) -> None:
        self._stop_event.set()
        with self._lock:
            worker = self._worker_thread
            self._worker_thread = None
            self._stop_capture_only_locked()
            if mark_disabled_in_config:
                self._config.enabled = False
                self._config.muted = False
                self._persist_config_safe()
            elif mark_muted:
                self._config.muted = True
            if clear_error:
                self._last_error = None
            if self._state != WakeWordState.DISABLED:
                msg = (
                    "Mikrofon dibisukan sementara dan handle OS dilepas."
                    if mark_muted
                    else "Wake Word dinonaktifkan dan mikrofon dilepas."
                )
                self._set_state_locked(WakeWordState.DISABLED, msg)

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.5)

    def _build_event_locked(
        self,
        *,
        event_type: str,
        state: WakeWordState,
        score: float = 0.0,
        detection_latency_ms: float = 0.0,
        pre_roll_ms: int = 0,
        message: str = "",
    ) -> WakeWordEvent:
        info = self._model_info
        return WakeWordEvent(
            event_id=f"ww-{uuid.uuid4().hex[:10]}",
            event_type=event_type,
            timestamp_utc=utc_now_iso(),
            state=state.value,
            model_id=info.model_id if info else self._config.model_id,
            active_phrase=info.active_phrase if info else PLACEHOLDER_WAKE_PHRASE,
            target_phrase=info.target_phrase if info else TARGET_WAKE_PHRASE,
            is_placeholder_model=info.is_placeholder_model if info else True,
            score=score,
            threshold=self._config.threshold,
            vad_threshold=self._config.vad_threshold,
            vad_enabled=bool(self._config.vad_threshold > 0.0),
            detection_latency_ms=detection_latency_ms,
            pre_roll_ms=pre_roll_ms,
            handoff_status="placeholder_no_stt",
            grants_identity_or_auth=False,
            message=message,
        )

    def _dispatch_event_locked(self, event: WakeWordEvent) -> None:
        self._recent_events.append(event)
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass

    def _set_state_locked(
        self,
        new_state: WakeWordState,
        message: str = "",
        *,
        event_type: str = "state_changed",
    ) -> WakeWordEvent:
        self._state = new_state
        ev = self._build_event_locked(
            event_type=event_type,
            state=new_state,
            message=message,
        )
        self._dispatch_event_locked(ev)
        return ev

    def _worker_loop(self) -> None:
        """Dedicated audio processing worker: frames 1280-sample chunks and drives the state machine."""
        remainder = np.empty(0, dtype=np.int16)
        consecutive_hits = 0
        wake_hold_until: float = 0.0
        cooldown_until: float = 0.0

        while not self._stop_event.is_set():
            with self._lock:
                cap = self._capture
                adapter = self._adapter
                cur_state = self._state
                threshold = self._config.threshold
                patience = self._config.patience_frames
                cooldown_s = self._config.cooldown_seconds
                hold_s = self._config.wake_detected_hold_seconds

            if cap is None or adapter is None:
                break

            now_m = time.perf_counter()
            if cur_state == WakeWordState.WAKE_DETECTED and now_m >= wake_hold_until:
                with self._lock:
                    if self._state == WakeWordState.WAKE_DETECTED and not self._stop_event.is_set():
                        self._set_state_locked(
                            WakeWordState.COOLDOWN,
                            f"Cooldown aktif ({cooldown_s:.1f}s) untuk mencegah aktivasi ganda.",
                        )
                        cur_state = WakeWordState.COOLDOWN
                        cooldown_until = time.perf_counter() + cooldown_s

            elif cur_state == WakeWordState.COOLDOWN and now_m >= cooldown_until:
                adapter.reset()
                consecutive_hits = 0
                with self._lock:
                    if self._state == WakeWordState.COOLDOWN and not self._stop_event.is_set():
                        self._set_state_locked(
                            WakeWordState.STANDBY,
                            "Kembali ke mode STANDBY.",
                        )
                        cur_state = WakeWordState.STANDBY

            chunk = cap.read_chunk(timeout=0.08)
            if chunk is None:
                continue

            capture_lat_ms = max(0.0, (time.perf_counter() - chunk.captured_monotonic_s) * 1000.0)
            self._capture_ms_ema = (
                capture_lat_ms
                if self._capture_ms_ema == 0.0
                else (0.85 * self._capture_ms_ema + 0.15 * capture_lat_ms)
            )

            samples = chunk.pcm_16k_int16
            if samples.size == 0:
                continue

            self._pre_roll.push(samples)
            if remainder.size > 0:
                combined = np.concatenate((remainder, samples))
            else:
                combined = samples

            offset = 0
            total = int(combined.size)
            while offset + FRAME_SAMPLES_16K <= total and not self._stop_event.is_set():
                frame = combined[offset : offset + FRAME_SAMPLES_16K]
                offset += FRAME_SAMPLES_16K

                # During WAKE_DETECTED or COOLDOWN we keep pre-roll fresh without triggering detections
                if cur_state != WakeWordState.STANDBY:
                    continue

                try:
                    score, infer_ms = adapter.score_frame(frame)
                except Exception as exc:
                    with self._lock:
                        self._last_error = f"Kesalahan inferensi wake-word: {exc}"
                        self._stop_capture_only_locked()
                        self._set_state_locked(WakeWordState.ERROR, self._last_error, event_type="error")
                    return

                self._infer_ms_ema = (
                    infer_ms
                    if self._infer_ms_ema == 0.0
                    else (0.85 * self._infer_ms_ema + 0.15 * infer_ms)
                )
                vad_infer_ms = float(getattr(adapter, "last_vad_infer_ms", 0.0) or 0.0)
                vad_score = getattr(adapter, "last_vad_score", None)
                if vad_infer_ms > 0.0:
                    self._vad_infer_ms_ema = (
                        vad_infer_ms
                        if self._vad_infer_ms_ema == 0.0
                        else (0.85 * self._vad_infer_ms_ema + 0.15 * vad_infer_ms)
                    )
                with self._lock:
                    self._metrics.frames_processed += 1
                    self._metrics.avg_frame_infer_ms = self._infer_ms_ema
                    self._metrics.avg_vad_infer_ms = self._vad_infer_ms_ema if self._metrics.vad_enabled else 0.0
                    self._metrics.avg_capture_latency_ms = self._capture_ms_ema
                    self._metrics.last_score = score
                    self._metrics.last_vad_score = vad_score

                if score >= threshold:
                    consecutive_hits += 1
                else:
                    consecutive_hits = 0

                if consecutive_hits >= patience:
                    det_latency_ms = max(
                        infer_ms,
                        (time.perf_counter() - chunk.captured_monotonic_s) * 1000.0,
                    )
                    pre_roll_ms = self._pre_roll.filled_ms
                    # Reset rolling predictions immediately so trailing syllables cannot re-fire
                    adapter.reset()
                    consecutive_hits = 0

                    cb_event: Optional[WakeWordEvent] = None
                    with self._lock:
                        if self._state != WakeWordState.STANDBY or self._stop_event.is_set():
                            break
                        self._state = WakeWordState.WAKE_DETECTED
                        self._wake_count += 1
                        self._metrics.last_detection_latency_ms = det_latency_ms
                        wake_ev = self._build_event_locked(
                            event_type="wake_detected",
                            state=WakeWordState.WAKE_DETECTED,
                            score=score,
                            detection_latency_ms=det_latency_ms,
                            pre_roll_ms=pre_roll_ms,
                            message="Wake phrase terdeteksi secara lokal (CPU ONNX).",
                        )
                        self._last_wake_event = wake_ev
                        self._dispatch_event_locked(wake_ev)

                        # Next-stage handoff placeholder event (Section 6 — NO STT in Voice V0.1)
                        handoff_ev = self._build_event_locked(
                            event_type="voice_handoff_placeholder",
                            state=WakeWordState.WAKE_DETECTED,
                            score=score,
                            detection_latency_ms=det_latency_ms,
                            pre_roll_ms=pre_roll_ms,
                            message=(
                                "Placeholder handoff interaksi suara: siap meneruskan pre-roll "
                                f"({pre_roll_ms} ms) ke modul STT pada milestone berikutnya."
                            ),
                        )
                        self._dispatch_event_locked(handoff_ev)
                        cb_event = wake_ev

                    if cb_event is not None and self._on_wake_callback is not None:
                        try:
                            self._on_wake_callback(cb_event)
                        except Exception as exc:
                            logger.debug("Wake callback skipped safely: %s", exc)

                    cur_state = WakeWordState.WAKE_DETECTED
                    wake_hold_until = time.perf_counter() + hold_s
                    break

            remainder = combined[offset:].copy() if offset < total else np.empty(0, dtype=np.int16)
