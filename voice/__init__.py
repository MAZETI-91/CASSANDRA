"""Isolated local-first Voice subsystem for CASSANDRA (Voice V0.1: openWakeWord).

Scope of Voice V0.1:
- Offline CPU-only Wake Word detection via openWakeWord + ONNX Runtime.
- Explicit 6-state machine: DISABLED, INITIALIZING, STANDBY, WAKE_DETECTED, COOLDOWN, ERROR.
- Single authoritative microphone capture with explicit resampling to 16 kHz mono int16.
- Bounded in-memory pre-roll ring buffer (zero disk writes, zero audio logging).
- Custom 'Hey Cassandra' preparation & evaluation pipeline (never uses unconsented voice data).
"""

from voice.audio_capture import (
    AudioCaptureError,
    AudioPreRollRingBuffer,
    CapturedAudioChunk,
    MicrophoneAudioCapture,
    list_audio_input_devices,
    resample_to_16k_mono_int16,
    resolve_input_device,
)
from voice.types import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_PATIENCE_FRAMES,
    DEFAULT_PRE_ROLL_SECONDS,
    DEFAULT_VAD_THRESHOLD,
    DEFAULT_WAKE_THRESHOLD,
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
)
from voice.vad import (
    StandaloneSileroVAD,
    ensure_openwakeword_silero_vad_available,
    is_silero_vad_model_available,
)
from voice.voice_input import (
    VoiceInputResult,
    VoiceInputService,
    VoiceInputState,
    pcm_int16_to_wav_bytes,
)
from voice.wake_word_engine import (
    LoadedWakeWordModelInfo,
    OpenWakeWordAdapter,
    WakeWordEngine,
    WakeWordModelAdapter,
    WakeWordModelError,
    resolve_wakeword_model_spec,
)
from voice.wake_word_service import WakeWordService

__all__ = [
    "AudioCaptureError",
    "AudioInputDevice",
    "AudioPreRollRingBuffer",
    "CapturedAudioChunk",
    "DEFAULT_COOLDOWN_SECONDS",
    "DEFAULT_PATIENCE_FRAMES",
    "DEFAULT_PRE_ROLL_SECONDS",
    "DEFAULT_VAD_THRESHOLD",
    "DEFAULT_WAKE_THRESHOLD",
    "FRAME_SAMPLES_16K",
    "LoadedWakeWordModelInfo",
    "MicrophoneAudioCapture",
    "OpenWakeWordAdapter",
    "PLACEHOLDER_MODEL_ID",
    "PLACEHOLDER_WAKE_PHRASE",
    "StandaloneSileroVAD",
    "TARGET_SAMPLE_RATE",
    "TARGET_WAKE_PHRASE",
    "VoiceInputResult",
    "VoiceInputService",
    "VoiceInputState",
    "WakeWordConfig",
    "WakeWordEngine",
    "WakeWordEvent",
    "WakeWordMetrics",
    "WakeWordModelAdapter",
    "WakeWordModelError",
    "WakeWordService",
    "WakeWordState",
    "WakeWordStatus",
    "ensure_openwakeword_silero_vad_available",
    "is_silero_vad_model_available",
    "list_audio_input_devices",
    "pcm_int16_to_wav_bytes",
    "resample_to_16k_mono_int16",
    "resolve_input_device",
    "resolve_wakeword_model_spec",
]
