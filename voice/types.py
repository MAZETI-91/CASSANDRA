"""Typed contracts, state machine enums, and privacy-safe telemetry for CASSANDRA Voice V0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


TARGET_SAMPLE_RATE = 16000
FRAME_SAMPLES_16K = 1280  # 80 ms @ 16 kHz (exact openWakeWord native chunk)
DEFAULT_WAKE_THRESHOLD = 0.50
DEFAULT_VAD_THRESHOLD = 0.35  # Empirically chosen via VAD sweep (0.00-0.80); 0.0 = disabled
DEFAULT_COOLDOWN_SECONDS = 2.0
DEFAULT_PRE_ROLL_SECONDS = 1.0
DEFAULT_PATIENCE_FRAMES = 2
TARGET_WAKE_PHRASE = "Hey Cassandra"
PLACEHOLDER_MODEL_ID = "hey_jarvis_v0.1"
PLACEHOLDER_WAKE_PHRASE = "Hey Jarvis"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WakeWordState(str, Enum):
    """Explicit wake-word lifecycle state machine (Voice V0.1 Section 6)."""

    DISABLED = "DISABLED"
    INITIALIZING = "INITIALIZING"
    STANDBY = "STANDBY"
    WAKE_DETECTED = "WAKE_DETECTED"
    COOLDOWN = "COOLDOWN"
    ERROR = "ERROR"


@dataclass(frozen=True)
class AudioInputDevice:
    """Metadata describing an available local audio input device (no audio content)."""

    index: int
    name: str
    hostapi: str
    max_input_channels: int
    default_samplerate: int
    is_default: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "hostapi": self.hostapi,
            "max_input_channels": self.max_input_channels,
            "default_samplerate": self.default_samplerate,
            "is_default": self.is_default,
        }


@dataclass
class WakeWordConfig:
    """Persisted user-configurable wake-word settings (Default: OFF)."""

    enabled: bool = False
    muted: bool = False
    threshold: float = DEFAULT_WAKE_THRESHOLD
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    device_index: Optional[int] = None
    device_name: Optional[str] = None
    model_id: str = PLACEHOLDER_MODEL_ID
    model_path: Optional[str] = None
    pre_roll_seconds: float = DEFAULT_PRE_ROLL_SECONDS
    patience_frames: int = DEFAULT_PATIENCE_FRAMES
    wake_detected_hold_seconds: float = 0.35

    def clamp_inplace(self) -> None:
        self.threshold = round(max(0.10, min(0.95, float(self.threshold))), 3)
        raw_vad = float(self.vad_threshold)
        self.vad_threshold = 0.0 if raw_vad <= 0.0 else round(max(0.05, min(0.95, raw_vad)), 3)
        self.cooldown_seconds = round(max(0.50, min(15.0, float(self.cooldown_seconds))), 2)
        self.pre_roll_seconds = round(max(0.24, min(3.0, float(self.pre_roll_seconds))), 2)
        self.patience_frames = max(1, min(6, int(self.patience_frames)))
        self.wake_detected_hold_seconds = round(
            max(0.05, min(2.0, float(self.wake_detected_hold_seconds))), 2
        )

    @classmethod
    def from_dict(cls, raw: Optional[dict[str, Any]]) -> "WakeWordConfig":
        data = raw if isinstance(raw, dict) else {}
        cfg = cls(
            enabled=bool(data.get("enabled", False)),
            muted=bool(data.get("muted", False)),
            threshold=float(data.get("threshold", DEFAULT_WAKE_THRESHOLD)),
            vad_threshold=float(data.get("vad_threshold", DEFAULT_VAD_THRESHOLD)),
            cooldown_seconds=float(data.get("cooldown_seconds", DEFAULT_COOLDOWN_SECONDS)),
            device_index=(
                int(data["device_index"])
                if data.get("device_index") is not None and str(data.get("device_index")).strip() != ""
                else None
            ),
            device_name=(str(data["device_name"]).strip() or None) if data.get("device_name") else None,
            model_id=str(data.get("model_id") or PLACEHOLDER_MODEL_ID).strip() or PLACEHOLDER_MODEL_ID,
            model_path=(str(data["model_path"]).strip() or None) if data.get("model_path") else None,
            pre_roll_seconds=float(data.get("pre_roll_seconds", DEFAULT_PRE_ROLL_SECONDS)),
            patience_frames=int(data.get("patience_frames", DEFAULT_PATIENCE_FRAMES)),
            wake_detected_hold_seconds=float(data.get("wake_detected_hold_seconds", 0.35)),
        )
        cfg.clamp_inplace()
        return cfg

    def to_persisted_dict(self) -> dict[str, Any]:
        """Serialize only safe configuration fields to configs/app_config.json."""
        self.clamp_inplace()
        return {
            "enabled": bool(self.enabled),
            "threshold": self.threshold,
            "vad_threshold": self.vad_threshold,
            "cooldown_seconds": self.cooldown_seconds,
            "device_index": self.device_index,
            "device_name": self.device_name,
            "model_id": self.model_id,
            "model_path": self.model_path,
            "pre_roll_seconds": self.pre_roll_seconds,
            "patience_frames": self.patience_frames,
        }


@dataclass(frozen=True)
class WakeWordEvent:
    """Privacy-safe metadata event emitted on wake detection or state change.

    Security invariants:
    - NEVER contains raw microphone PCM bytes or audio dumps.
    - ``grants_identity_or_auth`` is ALWAYS False (wake word is NOT speaker auth).
    """

    event_id: str
    event_type: str  # wake_detected | voice_handoff_placeholder | state_changed | error
    timestamp_utc: str
    state: str
    model_id: str
    active_phrase: str
    target_phrase: str
    is_placeholder_model: bool
    score: float = 0.0
    threshold: float = DEFAULT_WAKE_THRESHOLD
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    vad_enabled: bool = False
    detection_latency_ms: float = 0.0
    pre_roll_ms: int = 0
    handoff_status: str = "placeholder_no_stt"
    grants_identity_or_auth: bool = False
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp_utc": self.timestamp_utc,
            "state": self.state,
            "model_id": self.model_id,
            "active_phrase": self.active_phrase,
            "target_phrase": self.target_phrase,
            "is_placeholder_model": self.is_placeholder_model,
            "score": round(float(self.score), 4),
            "threshold": round(float(self.threshold), 3),
            "vad_threshold": round(float(self.vad_threshold), 3),
            "vad_enabled": bool(self.vad_enabled),
            "detection_latency_ms": round(float(self.detection_latency_ms), 2),
            "pre_roll_ms": int(self.pre_roll_ms),
            "handoff_status": self.handoff_status,
            "grants_identity_or_auth": False,
            "message": self.message,
        }


@dataclass
class WakeWordMetrics:
    """Operational telemetry (CPU-only ONNX, RAM, frame latencies — zero raw audio)."""

    init_time_ms: float = 0.0
    avg_frame_infer_ms: float = 0.0
    avg_vad_infer_ms: float = 0.0
    avg_capture_latency_ms: float = 0.0
    last_detection_latency_ms: float = 0.0
    last_score: float = 0.0
    last_vad_score: Optional[float] = None
    frames_processed: int = 0
    dropped_frames: int = 0
    overflow_count: int = 0
    pre_roll_buffer_bytes: int = 0
    worker_rss_mb: float = 0.0
    onnx_delta_ram_mb: float = 0.0
    dedicated_vram_delta_mb: float = 0.0
    execution_provider: str = "CPUExecutionProvider"
    vad_enabled: bool = False
    vad_execution_provider: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "init_time_ms": round(self.init_time_ms, 2),
            "avg_frame_infer_ms": round(self.avg_frame_infer_ms, 3),
            "avg_vad_infer_ms": round(self.avg_vad_infer_ms, 3),
            "avg_capture_latency_ms": round(self.avg_capture_latency_ms, 3),
            "last_detection_latency_ms": round(self.last_detection_latency_ms, 2),
            "last_score": round(self.last_score, 4),
            "last_vad_score": round(float(self.last_vad_score), 4) if self.last_vad_score is not None else None,
            "frames_processed": self.frames_processed,
            "dropped_frames": self.dropped_frames,
            "overflow_count": self.overflow_count,
            "pre_roll_buffer_bytes": self.pre_roll_buffer_bytes,
            "worker_rss_mb": round(self.worker_rss_mb, 2),
            "onnx_delta_ram_mb": round(self.onnx_delta_ram_mb, 2),
            "dedicated_vram_delta_mb": round(self.dedicated_vram_delta_mb, 2),
            "execution_provider": self.execution_provider,
            "vad_enabled": bool(self.vad_enabled),
            "vad_execution_provider": self.vad_execution_provider,
        }


@dataclass
class WakeWordStatus:
    """Truthful live backend state exposed to the Tauri UI (never simulated)."""

    state: WakeWordState
    enabled: bool
    muted: bool
    microphone_active: bool
    device_index: Optional[int]
    device_name: Optional[str]
    native_samplerate: Optional[int]
    target_samplerate: int
    frame_samples: int
    threshold: float
    cooldown_seconds: float
    model_id: str
    active_phrase: str
    target_phrase: str
    is_placeholder_model: bool
    custom_model_validated: bool
    model_license: str
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    vad_enabled: bool = False
    vad_model_available: bool = False
    vad_role_note: str = "wake_word_prediction_filter_only"
    last_error: Optional[str] = None
    wake_count: int = 0
    last_wake_event: Optional[WakeWordEvent] = None
    metrics: WakeWordMetrics = field(default_factory=WakeWordMetrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "enabled": self.enabled,
            "muted": self.muted,
            "microphone_active": self.microphone_active,
            "device_index": self.device_index,
            "device_name": self.device_name,
            "native_samplerate": self.native_samplerate,
            "target_samplerate": self.target_samplerate,
            "frame_samples": self.frame_samples,
            "threshold": self.threshold,
            "vad_threshold": self.vad_threshold,
            "vad_enabled": self.vad_enabled,
            "vad_model_available": self.vad_model_available,
            "vad_role_note": self.vad_role_note,
            "cooldown_seconds": self.cooldown_seconds,
            "model_id": self.model_id,
            "active_phrase": self.active_phrase,
            "target_phrase": self.target_phrase,
            "is_placeholder_model": self.is_placeholder_model,
            "custom_model_validated": self.custom_model_validated,
            "model_license": self.model_license,
            "last_error": self.last_error,
            "wake_count": self.wake_count,
            "last_wake_event": self.last_wake_event.to_dict() if self.last_wake_event else None,
            "metrics": self.metrics.to_dict(),
            "privacy_guarantees": {
                "on_device_only": True,
                "raw_audio_persisted_to_disk": False,
                "audio_uploaded": False,
                "grants_speaker_authentication": False,
            },
        }
