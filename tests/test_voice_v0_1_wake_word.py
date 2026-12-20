"""Voice V0.1 Functional, Privacy, Security, State Machine & API Integration Tests.

Covers all 10 required functional tests (Section 10) plus privacy/security/honesty invariants:
1. Enable Wake Word (DISABLED -> INITIALIZING -> STANDBY; default OFF at startup).
2. Disable Wake Word (STANDBY -> DISABLED; mic released & pre-roll zeroed).
3. Start microphone capture (explicit resampling 48 kHz & 44.1 kHz -> 16 kHz mono int16 + pre-roll).
4. Stop microphone capture & immediate Mute/Unmute.
5. Detect a supported wake phrase (emits wake_detected + voice_handoff_placeholder).
6. Prevent duplicate triggers (patience + buffer reset + cooldown).
7. Handle microphone unavailable / permission denied gracefully (ERROR state, recoverable).
8. Handle model loading failure gracefully (ERROR state, recoverable).
9. Handle application shutdown while listening (clean release, zero dangling worker threads).
10. Re-enable after disabling cleanly.
+ Privacy & non-authentication invariants (no raw audio on disk, no identity/owner escalation).
+ Custom 'Hey Cassandra' honesty gate (never claims active without consented real + synthetic validation).
+ Production Gemma Full-VRAM D3 config invariance.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from core.local_api_server import CassandraCoreRuntime, create_api_server
from voice.audio_capture import (
    AudioCaptureError,
    AudioPreRollRingBuffer,
    MicrophoneAudioCapture,
    resample_to_16k_mono_int16,
)
from voice.custom_model_pipeline import (
    WakeWordEvaluationSummary,
    audit_custom_dataset_readiness,
    init_custom_training_workspace,
    write_custom_model_manifest,
)
from voice.types import (
    FRAME_SAMPLES_16K,
    PLACEHOLDER_MODEL_ID,
    PLACEHOLDER_WAKE_PHRASE,
    TARGET_SAMPLE_RATE,
    TARGET_WAKE_PHRASE,
    WakeWordConfig,
    WakeWordEvent,
    WakeWordState,
)
from voice.vad import (
    StandaloneSileroVAD,
    ensure_openwakeword_silero_vad_available,
    is_silero_vad_model_available,
)
from voice.wake_word_engine import (
    DEFAULT_OWW_MODELS_DIR,
    LoadedWakeWordModelInfo,
    OpenWakeWordAdapter,
    WakeWordModelAdapter,
    WakeWordModelError,
    resolve_wakeword_model_spec,
)
from voice.wake_word_service import WakeWordService

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FakeAudioStream:
    """Deterministic fake microphone stream pushing synthetic 16 kHz mono float32 chunks."""

    def __init__(self, callback: Any, *, chunks_to_emit: Sequence[np.ndarray] = (), interval_s: float = 0.015) -> None:
        self._callback = callback
        self._chunks = list(chunks_to_emit)
        self._interval_s = interval_s
        self.started = False
        self.stopped = False
        self.closed = False
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.started = True
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        idx = 0
        while not self._stop_ev.is_set():
            if idx < len(self._chunks):
                chunk = self._chunks[idx]
                idx += 1
            else:
                chunk = np.zeros((FRAME_SAMPLES_16K, 1), dtype=np.float32)
            self._callback(chunk, len(chunk), None, None)
            self._stop_ev.wait(self._interval_s)

    def stop(self) -> None:
        self.stopped = True
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def close(self) -> None:
        self.closed = True
        self.stop()


class _ScriptedWakeAdapter(WakeWordModelAdapter):
    """Deterministic score sequence adapter for testing state machine & cooldown transitions."""

    def __init__(self, scores: Sequence[float], *, fail_on_load: bool = False) -> None:
        self._scores = list(scores)
        self._idx = 0
        self._fail_on_load = fail_on_load
        self._info: Optional[LoadedWakeWordModelInfo] = None
        self.reset_calls = 0
        self.unloaded = False

    @property
    def info(self) -> Optional[LoadedWakeWordModelInfo]:
        return self._info

    def load(self) -> LoadedWakeWordModelInfo:
        if self._fail_on_load:
            raise WakeWordModelError("Simulasi kegagalan pemuatan model ONNX.")
        self._info = LoadedWakeWordModelInfo(
            model_id=PLACEHOLDER_MODEL_ID,
            model_path=Path("fake_hey_jarvis_v0.1.onnx"),
            melspec_path=Path("fake_melspectrogram.onnx"),
            embedding_path=Path("fake_embedding_model.onnx"),
            active_phrase=PLACEHOLDER_WAKE_PHRASE,
            target_phrase=TARGET_WAKE_PHRASE,
            is_placeholder_model=True,
            custom_model_validated=False,
            model_license="CC BY-NC-SA 4.0 (placeholder)",
            execution_provider="CPUExecutionProvider",
            init_time_ms=12.5,
            onnx_delta_ram_mb=18.0,
        )
        return self._info

    def score_frame(self, pcm_16k_int16: np.ndarray) -> tuple[float, float]:
        _ = pcm_16k_int16
        if self._idx < len(self._scores):
            val = self._scores[self._idx]
            self._idx += 1
        else:
            val = 0.01
        return float(val), 1.8

    def reset(self) -> None:
        self.reset_calls += 1
        # Simulate openWakeWord rolling feature buffer flush: drop remaining scores of the same utterance
        while self._idx < len(self._scores) and self._scores[self._idx] >= 0.50:
            self._idx += 1

    def unload(self) -> None:
        self.unloaded = True
        self._info = None


class _FailingCapture(MicrophoneAudioCapture):
    def __init__(self, message: str) -> None:
        super().__init__()
        self._msg = message

    def open(self) -> Any:
        raise AudioCaptureError(self._msg)


def _http_json(base_url: str, token: str, method: str, path: str, body: Optional[dict] = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Audio Resampling & Bounded Pre-Roll Ring Buffer
# ---------------------------------------------------------------------------


def test_explicit_resampling_and_bounded_preroll_buffer() -> None:
    # 48 kHz stereo (WASAPI native) -> 16 kHz mono int16 (exact 1/3 ratio)
    t48 = np.linspace(0.0, 0.08, 3840, endpoint=False, dtype=np.float32)
    stereo_48 = np.stack([0.4 * np.sin(2 * np.pi * 440.0 * t48), 0.4 * np.sin(2 * np.pi * 440.0 * t48)], axis=1)
    out_48 = resample_to_16k_mono_int16(stereo_48, src_samplerate=48000)
    assert out_48.dtype == np.int16
    assert out_48.ndim == 1
    assert out_48.size == FRAME_SAMPLES_16K

    # 44.1 kHz stereo (MME/DirectSound native) -> 16 kHz mono int16
    stereo_44 = np.zeros((3528, 2), dtype=np.float32)
    out_44 = resample_to_16k_mono_int16(stereo_44, src_samplerate=44100)
    assert out_44.dtype == np.int16
    assert abs(out_44.size - FRAME_SAMPLES_16K) <= 2

    # Bounded ring buffer: pushing 3 seconds into 1-second ring keeps fixed capacity & zeroes on clear()
    ring = AudioPreRollRingBuffer(duration_seconds=1.0, sample_rate=TARGET_SAMPLE_RATE)
    assert ring.capacity_bytes == TARGET_SAMPLE_RATE * 2  # 32,000 bytes
    for i in range(40):
        ring.push(np.full(FRAME_SAMPLES_16K, i + 1, dtype=np.int16))
    snap = ring.snapshot_int16()
    assert snap.size == TARGET_SAMPLE_RATE
    assert ring.filled_ms == 1000
    assert int(snap[-1]) == 40
    ring.clear()
    assert ring.filled_ms == 0
    assert ring.snapshot_int16().size == 0


# ---------------------------------------------------------------------------
# 2. Real openWakeWord ONNX CPU-Only Adapter Verification
# ---------------------------------------------------------------------------


def test_real_openwakeword_onnx_cpu_only_inference_and_placeholder_honesty() -> None:
    adapter = OpenWakeWordAdapter(
        model_id=PLACEHOLDER_MODEL_ID,
        models_dir=DEFAULT_OWW_MODELS_DIR,
        ncpu=1,
    )
    info = adapter.load()
    try:
        assert info.execution_provider == "CPUExecutionProvider"
        assert info.expected_samplerate == TARGET_SAMPLE_RATE
        assert info.expected_frame_samples == FRAME_SAMPLES_16K
        assert info.is_placeholder_model is True
        assert info.custom_model_validated is False
        assert info.active_phrase == PLACEHOLDER_WAKE_PHRASE
        assert info.target_phrase == TARGET_WAKE_PHRASE

        # Feed 5 silent 80ms frames -> score stays near 0, fast CPU inference
        silence = np.zeros(FRAME_SAMPLES_16K, dtype=np.int16)
        for _ in range(5):
            score, infer_ms = adapter.score_frame(silence)
            assert 0.0 <= score < 0.20
            assert infer_ms >= 0.0
    finally:
        adapter.unload()
        assert adapter.info is None


# ---------------------------------------------------------------------------
# 3. Functional Tests 1–10: State Machine, Duplicate Guard, Errors, Re-enable
# ---------------------------------------------------------------------------


def test_functional_enable_disable_detect_cooldown_dedupe_mute_and_reenable() -> None:
    created_streams: list[_FakeAudioStream] = []
    # Emit sustained high scores (0.85 for 10 frames!) to verify ONLY ONE wake event fires
    adapter_holder: list[_ScriptedWakeAdapter] = []

    def _make_adapter(_cfg: WakeWordConfig) -> WakeWordModelAdapter:
        a = _ScriptedWakeAdapter([0.05, 0.10, 0.82, 0.88, 0.91, 0.89, 0.87, 0.85, 0.02, 0.01])
        adapter_holder.append(a)
        return a

    def _make_capture(_cfg: WakeWordConfig) -> MicrophoneAudioCapture:
        def _factory(callback: Any) -> _FakeAudioStream:
            st = _FakeAudioStream(callback, interval_s=0.01)
            created_streams.append(st)
            return st

        return MicrophoneAudioCapture(stream_factory=_factory)

    persisted: list[dict[str, Any]] = []
    wake_events: list[WakeWordEvent] = []

    cfg = WakeWordConfig(
        enabled=False,
        threshold=0.50,
        cooldown_seconds=0.50,
        patience_frames=2,
        wake_detected_hold_seconds=0.08,
    )
    svc = WakeWordService(
        config=cfg,
        adapter_factory=_make_adapter,
        capture_factory=_make_capture,
        on_config_persist=lambda c: persisted.append(c.to_persisted_dict()),
        on_wake_callback=lambda ev: wake_events.append(ev),
    )

    # Default state MUST be DISABLED (no mic opened before opt-in!)
    assert svc.get_state() == WakeWordState.DISABLED
    assert len(created_streams) == 0
    assert svc.get_status().microphone_active is False

    # Functional 1 & 3: Enable & start capture -> STANDBY -> WAKE_DETECTED -> COOLDOWN -> STANDBY
    sub_q = svc.subscribe()
    svc.start()
    assert len(created_streams) == 1
    assert created_streams[0].started is True

    # Wait for detection + cooldown cycle
    deadline = time.perf_counter() + 2.5
    while time.perf_counter() < deadline:
        if svc.get_status().wake_count >= 1 and svc.get_state() == WakeWordState.STANDBY:
            break
        time.sleep(0.03)

    # Functional 5 & 6: Exactly ONE wake event despite 6 consecutive high-scoring frames!
    st_after = svc.get_status()
    assert st_after.wake_count == 1
    assert len(wake_events) == 1
    assert wake_events[0].grants_identity_or_auth is False
    assert wake_events[0].handoff_status == "placeholder_no_stt"
    assert wake_events[0].pre_roll_ms > 0
    assert st_after.state == WakeWordState.STANDBY

    # Verify explicit state transitions & placeholder handoff event were emitted
    seen_types: list[str] = []
    seen_states: list[str] = []
    while not sub_q.empty():
        ev = sub_q.get_nowait()
        seen_types.append(ev.event_type)
        seen_states.append(ev.state)
    assert "wake_detected" in seen_types
    assert "voice_handoff_placeholder" in seen_types
    assert WakeWordState.INITIALIZING.value in seen_states
    assert WakeWordState.STANDBY.value in seen_states
    assert WakeWordState.WAKE_DETECTED.value in seen_states
    assert WakeWordState.COOLDOWN.value in seen_states

    # Immediate Mute releases OS microphone handle while preserving enabled=True
    svc.mute()
    assert svc.get_state() == WakeWordState.DISABLED
    assert svc.get_status().muted is True
    assert svc.get_status().microphone_active is False
    assert created_streams[0].closed is True

    # Unmute resumes cleanly
    svc.unmute()
    assert svc.get_state() == WakeWordState.STANDBY
    assert svc.get_status().muted is False
    assert svc.get_status().microphone_active is True
    assert len(created_streams) == 2

    # Functional 2 & 4: Disable stops capture & releases handle
    svc.stop()
    assert svc.get_state() == WakeWordState.DISABLED
    assert svc.get_status().enabled is False
    assert svc.get_status().microphone_active is False
    assert created_streams[1].closed is True

    # Functional 10: Re-enable after disabling cleanly
    svc.start()
    assert svc.get_state() == WakeWordState.STANDBY
    assert svc.get_status().microphone_active is True
    assert len(created_streams) == 3

    # Threshold update without crashing active stream
    svc.set_threshold(0.65)
    assert svc.get_status().threshold == 0.65

    # Full release unloads ONNX adapter & closes stream
    svc.release()
    assert svc.get_state() == WakeWordState.DISABLED
    assert created_streams[2].closed is True
    assert adapter_holder[-1].unloaded is True


def test_functional_error_handling_mic_unavailable_and_model_load_failure() -> None:
    # Functional 7: Microphone unavailable / permission denied -> ERROR state, recoverable
    svc_mic_err = WakeWordService(
        config=WakeWordConfig(enabled=False),
        adapter_factory=lambda _c: _ScriptedWakeAdapter([0.0]),
        capture_factory=lambda _c: _FailingCapture("Izin akses mikrofon ditolak oleh Windows."),
    )
    try:
        svc_mic_err.start()
        assert False, "Expected AudioCaptureError"
    except AudioCaptureError as exc:
        assert "mikrofon" in str(exc).lower()
    st_mic = svc_mic_err.get_status()
    assert st_mic.state == WakeWordState.ERROR
    assert st_mic.microphone_active is False
    assert st_mic.last_error is not None
    svc_mic_err.release()

    # Functional 8: Model loading failure -> ERROR state cleanly, no crash
    svc_mdl_err = WakeWordService(
        config=WakeWordConfig(enabled=False),
        adapter_factory=lambda _c: _ScriptedWakeAdapter([0.0], fail_on_load=True),
        capture_factory=lambda _c: MicrophoneAudioCapture(
            stream_factory=lambda callback: _FakeAudioStream(callback)
        ),
    )
    try:
        svc_mdl_err.start()
        assert False, "Expected WakeWordModelError"
    except WakeWordModelError as exc:
        assert "onnx" in str(exc).lower()
    st_mdl = svc_mdl_err.get_status()
    assert st_mdl.state == WakeWordState.ERROR
    assert st_mdl.microphone_active is False
    svc_mdl_err.release()


# ---------------------------------------------------------------------------
# 4. Custom "Hey Cassandra" Honesty Gate & Privacy Invariants
# ---------------------------------------------------------------------------


def test_custom_hey_cassandra_honesty_gate_refuses_synthetic_only_claim(tmp_path: Path) -> None:
    ws = tmp_path / "hey_cassandra_ws"
    init_custom_training_workspace(ws)
    audit_empty = audit_custom_dataset_readiness(ws)
    assert audit_empty["ready_for_custom_training"] is False
    assert len(audit_empty["blockers"]) >= 2

    # Even if a fake custom ONNX file exists with synthetic-only manifest, resolver refuses to claim validated!
    custom_dir = tmp_path / "custom_models"
    custom_dir.mkdir(parents=True, exist_ok=True)
    fake_onnx = custom_dir / "hey_cassandra_v0.1.onnx"
    fake_onnx.write_bytes(b"fake-onnx-bytes")
    eval_dummy = WakeWordEvaluationSummary(
        model_id="hey_cassandra_v0.1",
        active_phrase="Hey Cassandra",
        threshold=0.5,
        patience_frames=2,
        cooldown_seconds=2.0,
        positive_clips=10,
        true_detections=10,
        false_rejections=0,
        true_positive_rate=1.0,
        negative_clips=5,
        negative_duration_seconds=30.0,
        false_activations=0,
        false_activations_per_hour=0.0,
        sufficient_negative_hours_for_fah_claim=False,
        avg_detection_latency_ms=85.0,
        avg_frame_infer_ms=4.0,
    )
    manifest_p = write_custom_model_manifest(
        fake_onnx,
        dataset_audit={"synthetic_positive_clips": 500, "consented_speakers_count": 0, "consented_real_positive_clips": 0},
        eval_summary=eval_dummy,
    )
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["validation_passed"] is False
    assert manifest["contains_consented_real_audio"] is False

    # Requesting 'hey_cassandra' falls back honestly to placeholder instead of claiming Hey Cassandra is ready
    spec = resolve_wakeword_model_spec(
        model_id="hey_cassandra",
        models_dir=DEFAULT_OWW_MODELS_DIR,
        custom_models_dir=custom_dir,
    )
    assert spec["is_placeholder_model"] is True
    assert spec["custom_model_validated"] is False
    assert spec["active_phrase"] == PLACEHOLDER_WAKE_PHRASE


# ---------------------------------------------------------------------------
# 5. Local API, Shutdown While Listening, and Non-Authentication Security
# ---------------------------------------------------------------------------


def test_local_api_wake_word_endpoints_shutdown_and_no_identity_escalation(tmp_path: Path) -> None:
    streams: list[_FakeAudioStream] = []

    runtime = CassandraCoreRuntime(
        db_path=tmp_path / "voice_api.db",
        rag_db_path=tmp_path / "voice_rag.db",
        conv_db_path=tmp_path / "voice_conv.db",
        pid_registry_path=tmp_path / "voice_pids.json",
        skip_preload=True,
    )
    # Inject deterministic fake stream + scripted high-score adapter into runtime's WakeWordService
    runtime.wake_word_service._adapter_factory = lambda _c: _ScriptedWakeAdapter([0.05, 0.90, 0.92, 0.01])
    runtime.wake_word_service._capture_factory = lambda _c: MicrophoneAudioCapture(
        stream_factory=lambda callback: (streams.append(_FakeAudioStream(callback, interval_s=0.01)) or streams[-1])
    )
    runtime.wake_word_service._config.cooldown_seconds = 0.50
    runtime.wake_word_service._config.patience_frames = 2
    runtime.wake_word_service._config.wake_detected_hold_seconds = 0.08

    token = "voice-test-token"
    srv = create_api_server(runtime, host="127.0.0.1", port=0, token=token)
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        # 1. Default status is OFF (DISABLED) and reflected in /v1/runtime/status
        code, st0 = _http_json(base_url, token, "GET", "/v1/voice/wake-word/status")
        assert code == 200
        assert st0["state"] == "DISABLED"
        assert st0["enabled"] is False
        assert st0["microphone_active"] is False
        assert st0["privacy_guarantees"]["raw_audio_persisted_to_disk"] is False
        assert st0["privacy_guarantees"]["grants_speaker_authentication"] is False

        # 2. Switch active speaker to unknown guest BEFORE wake detection to verify ZERO auth escalation!
        runtime.memory_manager.rename_profile(
            runtime.owner_profile.profile_id, "Aris", actor=runtime.owner_profile
        )
        runtime.speaker_service.start(identified=True)
        runtime.speaker_service.before_send("aku bukan Aris")
        assert runtime.speaker_service.speaker.is_unknown is True
        assert runtime.speaker_service.can_administer is False

        # 3. Enable via API -> detects wake phrase -> speaker MUST STILL be unknown guest!
        code_en, res_en = _http_json(base_url, token, "POST", "/v1/voice/wake-word/enable", {})
        assert code_en == 200
        assert res_en["ok"] is True

        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            _, st_now = _http_json(base_url, token, "GET", "/v1/voice/wake-word/status")
            if st_now["wake_count"] >= 1:
                break
            time.sleep(0.03)

        assert st_now["wake_count"] == 1
        assert runtime.speaker_service.speaker.is_unknown is True
        assert runtime.speaker_service.can_administer is False
        assert st_now["last_wake_event"]["grants_identity_or_auth"] is False

        # 4. PATCH config updates threshold, vad_threshold & cooldown cleanly
        code_cfg, res_cfg = _http_json(
            base_url,
            token,
            "PATCH",
            "/v1/voice/wake-word/config",
            {"threshold": 0.72, "vad_threshold": 0.35, "cooldown_seconds": 3.0},
        )
        assert code_cfg == 200
        assert res_cfg["wake_word"]["threshold"] == 0.72
        assert res_cfg["wake_word"]["vad_threshold"] == 0.35
        assert res_cfg["wake_word"]["vad_role_note"] == "wake_word_prediction_filter_only"
        assert res_cfg["wake_word"]["vad_model_available"] is True
        assert res_cfg["wake_word"]["cooldown_seconds"] == 3.0

        # 5. Events endpoint returns metadata-only events (no raw audio keys)
        code_ev, res_ev = _http_json(base_url, token, "GET", "/v1/voice/wake-word/events?limit=10")
        assert code_ev == 200
        assert any(e["event_type"] == "wake_detected" for e in res_ev["events"])
        assert all("pcm" not in json.dumps(e).lower() for e in res_ev["events"])

        # 6. Devices endpoint returns list without crashing
        code_dev, res_dev = _http_json(base_url, token, "GET", "/v1/voice/wake-word/devices")
        assert code_dev == 200
        assert isinstance(res_dev["devices"], list)

        # 7. Functional 9: Application shutdown while actively listening releases mic cleanly!
        assert runtime.wake_word_service.get_status().microphone_active is True
    finally:
        srv.shutdown()
        runtime.shutdown()

    assert runtime.wake_word_service.get_state() == WakeWordState.DISABLED
    assert runtime.wake_word_service.get_status().microphone_active is False
    assert all(s.closed for s in streams)
    # Verify ZERO audio files were saved in tmp_path
    assert list(tmp_path.rglob("*.wav")) == []
    assert list(tmp_path.rglob("*.pcm")) == []


def test_real_openwakeword_integrated_silero_vad_and_standalone_vad_cpu_only() -> None:
    import importlib.util

    # Dependency policy: NO separate Silero VAD, TEN VAD, or WebRTC VAD packages installed
    for forbidden in ("silero_vad", "webrtcvad", "ten_vad"):
        assert importlib.util.find_spec(forbidden) is None, f"Forbidden extra VAD package found: {forbidden}"

    assert is_silero_vad_model_available(DEFAULT_OWW_MODELS_DIR) is True
    vad_path = ensure_openwakeword_silero_vad_available(DEFAULT_OWW_MODELS_DIR)
    assert vad_path.is_file() and vad_path.stat().st_size > 0

    # 1. Integrated openWakeWord Model(vad_threshold=...) on ONNX Runtime CPUExecutionProvider
    adapter = OpenWakeWordAdapter(
        model_id=PLACEHOLDER_MODEL_ID,
        models_dir=DEFAULT_OWW_MODELS_DIR,
        vad_threshold=0.35,
        ncpu=1,
    )
    info = adapter.load()
    try:
        assert info.execution_provider == "CPUExecutionProvider"
        assert info.vad_enabled is True
        assert info.vad_threshold == 0.35
        assert info.vad_execution_provider == "CPUExecutionProvider"
        assert adapter._oww_model.vad.model.get_providers() == ["CPUExecutionProvider"]

        silence = np.zeros(FRAME_SAMPLES_16K, dtype=np.int16)
        for _ in range(8):
            score, infer_ms = adapter.score_frame(silence)
            assert score == 0.0
            assert infer_ms >= 0.0
        assert adapter.last_vad_score is not None and adapter.last_vad_score < 0.35

        # Live threshold update stays in place when > 0, requests reload when toggling to 0
        assert adapter.set_vad_threshold(0.45) is True
        assert adapter.info is not None and adapter.info.vad_threshold == 0.45
        assert adapter.set_vad_threshold(0.0) is False

        # Reset clears VAD prediction buffer too
        adapter.reset()
        assert len(adapter._oww_model.vad.prediction_buffer) == 0
    finally:
        adapter.unload()

    # 2. Preserved standalone openwakeword.vad.VAD capability (CPU-only)
    standalone = StandaloneSileroVAD(models_dir=DEFAULT_OWW_MODELS_DIR, n_threads=1)
    prov = standalone.load()
    try:
        assert prov == "CPUExecutionProvider"
        sil_score, sil_ms = standalone.score_frame(np.zeros(FRAME_SAMPLES_16K, dtype=np.int16))
        assert 0.0 <= sil_score < 0.35
        assert sil_ms >= 0.0

        real_speech = PROJECT_ROOT / "experiments" / "embeddinggemma2" / "datasets" / "audio" / "aud_indonesian_speech.wav"
        if real_speech.is_file():
            from voice.custom_model_pipeline import read_wav_as_16k_mono_int16

            standalone.reset()
            pcm, _ = read_wav_as_16k_mono_int16(real_speech)
            scores = []
            for off in range(0, pcm.size - FRAME_SAMPLES_16K + 1, FRAME_SAMPLES_16K):
                s, _ = standalone.score_frame(pcm[off : off + FRAME_SAMPLES_16K])
                scores.append(s)
            assert scores and max(scores) >= 0.50
    finally:
        standalone.unload()


def test_voice_input_single_mic_handoff_silero_vad_and_gemma_audio_profile(tmp_path: Path, monkeypatch: Any) -> None:
    from core.backends.llama_cpp_backend import LlamaCppBackend
    from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
    from core.model_profiles import (
        GEMMA4_AUDIO_FULL_VRAM_MODEL_ID,
        GEMMA4_D3_OVERRIDE_TENSOR,
        ModelProfileCatalog,
    )
    from desktop.main import load_app_config
    from voice.voice_input import VoiceInputService, VoiceInputState, pcm_int16_to_wav_bytes

    # 1. Verify on-demand Gemma 4 Full-VRAM + CPU-projector Audio profile keeps exact D3 GPU flags + --no-mmproj-offload
    cfg = load_app_config()
    catalog = ModelProfileCatalog.from_app_config(cfg, project_root=PROJECT_ROOT)
    audio_prof = catalog.get_profile(GEMMA4_AUDIO_FULL_VRAM_MODEL_ID)
    assert audio_prof is not None
    assert audio_prof.audio_enabled is True
    assert audio_prof.no_mmproj is False
    assert audio_prof.mmproj_offload is False
    assert audio_prof.override_tensor == GEMMA4_D3_OVERRIDE_TENSOR

    mgr = LlamaServerManager(config=LlamaServerConfig.from_app_config(cfg), project_root=PROJECT_ROOT)
    backend = LlamaCppBackend(server_manager=mgr, active_profile=audio_prof)
    backend.apply_profile(audio_prof)
    args = backend.server_manager.build_launch_args()
    assert "--no-mmproj" not in args
    assert "-mm" in args
    assert "--no-mmproj-offload" in args
    assert args[args.index("-ot") + 1] == GEMMA4_D3_OVERRIDE_TENSOR
    assert args[args.index("--lazy-mode") + 1] == "off"
    assert args[args.index("--load-mode") + 1] == "dio"

    # 2. Verify in-memory WAV encoding, long-audio pause-aligned auto-chunking, & Gemma Audio STT payload
    from voice.voice_input import split_pcm_for_gemma_audio

    long_audio = np.full(TARGET_SAMPLE_RATE * 65, 2500, dtype=np.int16)
    # Insert quiet valleys at 24s and 48s so auto-chunker splits at natural pauses
    long_audio[TARGET_SAMPLE_RATE * 24 : TARGET_SAMPLE_RATE * 25] = 0
    long_audio[TARGET_SAMPLE_RATE * 48 : TARGET_SAMPLE_RATE * 49] = 0
    segs = split_pcm_for_gemma_audio(long_audio, max_chunk_seconds=26.0)
    assert len(segs) == 3
    assert all(seg.size <= TARGET_SAMPLE_RATE * 26 for seg in segs)
    assert sum(seg.size for seg in segs) == long_audio.size

    pcm = np.zeros(TARGET_SAMPLE_RATE, dtype=np.int16)
    wav_bytes = pcm_int16_to_wav_bytes(pcm)
    assert wav_bytes[:4] == b"RIFF" and b"WAVE" in wav_bytes[:16]
    assert list(tmp_path.rglob("*.wav")) == []

    captured_payloads: list[dict[str, Any]] = []

    def _fake_http_post(host: str, port: int, path: str, payload: dict[str, Any], timeout_s: float, cancel_ev: Any):
        _ = host, port, timeout_s, cancel_ev
        assert path == "/v1/chat/completions"
        captured_payloads.append(payload)
        return (
            200,
            {
                "choices": [{"message": {"content": '"Selamat datang di Wikipedia."'}}],
                "timings": {"prompt_ms": 680.0, "predicted_per_second": 41.2},
            },
        )

    backend_mock = LlamaCppBackend(server_manager=mgr, active_profile=audio_prof, http_post_json=_fake_http_post)
    backend_mock.apply_profile(audio_prof)
    monkeypatch.setattr(LlamaCppBackend, "is_loaded", property(lambda _self: True))
    stt = backend_mock.transcribe_audio_wav(wav_bytes, language_hint="id")
    assert stt["text"] == "Selamat datang di Wikipedia."
    assert stt["prompt_ms"] == 680.0
    assert stt["tokens_per_second"] == 41.2
    assert len(captured_payloads) == 1
    content_parts = captured_payloads[0]["messages"][0]["content"]
    assert any(p.get("type") == "input_audio" and p["input_audio"]["format"] == "wav" for p in content_parts)

    # 3. Verify VoiceInputService pauses WakeWordService cleanly, records, transcribes, and resumes WakeWordService
    ww_streams: list[_FakeAudioStream] = []
    vi_streams: list[_FakeAudioStream] = []

    ww = WakeWordService(
        config=WakeWordConfig(enabled=False, threshold=0.50, cooldown_seconds=0.50),
        adapter_factory=lambda _c: _ScriptedWakeAdapter([0.01, 0.01]),
        capture_factory=lambda _c: MicrophoneAudioCapture(
            stream_factory=lambda callback: (ww_streams.append(_FakeAudioStream(callback, interval_s=0.01)) or ww_streams[-1])
        ),
    )
    ww.start()
    assert ww.get_status().microphone_active is True

    received_wavs: list[bytes] = []

    def _fake_transcribe(wb: bytes, lang: str) -> dict[str, Any]:
        received_wavs.append(wb)
        return {
            "text": "Halo Cassandra, siapa nama lengkapku?",
            "transcribe_ms": 845.0,
            "prompt_ms": 690.0,
            "tokens_per_second": 40.2,
            "model_id": GEMMA4_AUDIO_FULL_VRAM_MODEL_ID,
            "auto_switched_audio_profile": True,
        }

    # Produce 12 loud frames (~1s speech) to guarantee capture > 0.25s
    t_arr = np.linspace(0.0, 0.08, FRAME_SAMPLES_16K, endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 440.0 * t_arr)).reshape(-1, 1)
    vi = VoiceInputService(
        transcribe_fn=_fake_transcribe,
        wake_word_service=ww,
        gemma_audio_ready_fn=lambda: True,
        capture_factory=lambda _idx, _name: MicrophoneAudioCapture(
            stream_factory=lambda callback: (
                vi_streams.append(_FakeAudioStream(callback, chunks_to_emit=[tone] * 25, interval_s=0.01))
                or vi_streams[-1]
            )
        ),
    )
    try:
        st_start = vi.start_recording(mode="manual")
        assert st_start["state"] == VoiceInputState.RECORDING.value
        # Single microphone owner: Wake Word MUST have released its mic while Voice Input records!
        assert ww.get_status().microphone_active is False
        assert ww_streams[0].closed is True

        time.sleep(0.18)
        st_done = vi.stop_recording(wait=True, wait_timeout_s=5.0)
        assert st_done["state"] == VoiceInputState.IDLE.value
        assert len(received_wavs) == 1
        assert received_wavs[0][:4] == b"RIFF"
        assert st_done["last_result"]["transcript"] == "Halo Cassandra, siapa nama lengkapku?"
        assert vi_streams[0].closed is True
        # Wake Word MUST automatically resume cleanly after voice input ends!
        assert ww.get_status().microphone_active is True

        # 4. Verify 5-minute (300s) continuous Silero VAD standby is accepted with bounded pre-speech ring
        st_5m = vi.start_recording(mode="auto_vad", no_speech_timeout_s=300.0, silence_timeout_s=2.2)
        assert st_5m["state"] == VoiceInputState.RECORDING.value
        assert st_5m["remaining_standby_s"] > 290.0
        st_cancel = vi.cancel_recording()
        assert st_cancel["state"] == VoiceInputState.IDLE.value
    finally:
        vi.release()
        ww.release()


def test_production_gemma_d3_profile_untouched_by_voice_v0_1() -> None:
    rt = json.loads((PROJECT_ROOT / "configs" / "runtime_profiles.json").read_text(encoding="utf-8"))
    assert rt["primary_model_id"] == "gemma4-e4b-q4-k-m-text-fullvram"
    profs = {p["model_id"]: p for p in rt["profiles"]}
    d3 = profs["gemma4-e4b-q4-k-m-text-fullvram"]
    assert d3["reasoning_mode"] == "off"
    assert d3["lazy_mode"] == "off"
    assert d3["load_mode"] == "dio"
    assert d3["audio_enabled"] is False
    app_cfg = json.loads((PROJECT_ROOT / "configs" / "app_config.json").read_text(encoding="utf-8"))
    assert app_cfg["voice"]["wake_word"]["enabled"] is False


def test_validated_custom_hey_cassandra_model_resolves_and_runs_cpu_only_when_present() -> None:
    from voice.wake_word_engine import DEFAULT_CUSTOM_MODELS_DIR

    custom_onnx = DEFAULT_CUSTOM_MODELS_DIR / "hey_cassandra_v0.1.onnx"
    custom_manifest = DEFAULT_CUSTOM_MODELS_DIR / "hey_cassandra_v0.1.manifest.json"
    if not (custom_onnx.exists() and custom_manifest.exists()):
        return

    spec = resolve_wakeword_model_spec(model_id="hey_cassandra_v0.1")
    assert spec["model_id"] == "hey_cassandra_v0.1"
    assert spec["active_phrase"] == TARGET_WAKE_PHRASE
    assert spec["is_placeholder_model"] is False
    assert spec["custom_model_validated"] is True

    adapter = OpenWakeWordAdapter(model_id="hey_cassandra_v0.1", vad_threshold=0.35, ncpu=1)
    info = adapter.load()
    try:
        assert info.execution_provider == "CPUExecutionProvider"
        assert info.vad_enabled is True
        assert info.vad_execution_provider == "CPUExecutionProvider"
        assert info.active_phrase == TARGET_WAKE_PHRASE
        assert info.is_placeholder_model is False
        assert info.custom_model_validated is True
        silence = np.zeros(FRAME_SAMPLES_16K, dtype=np.int16)
        for _ in range(8):
            sc, infer_ms = adapter.score_frame(silence)
            assert 0.0 <= sc < 0.05
            assert infer_ms >= 0.0
    finally:
        adapter.unload()
