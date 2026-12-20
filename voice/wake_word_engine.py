"""Clean WakeWordEngine abstraction and isolated openWakeWord ONNX CPU-only adapter.

Architecture invariant (Voice V0.1 Section 11):
- Tauri frontend, Local API, and future VAD/STT engines depend ONLY on ``WakeWordEngine``
  and ``WakeWordStatus`` / ``WakeWordEvent`` — never on openWakeWord internals.
- ``OpenWakeWordAdapter`` encapsulates all openWakeWord & ONNX Runtime CPU-only details.
- Explicitly enforces ``providers=["CPUExecutionProvider"]`` (ZERO CUDA / ZERO VRAM).
- Strictly distinguishes placeholder/test models (e.g. ``hey_jarvis_v0.1.onnx``) from
  a validated custom ``"Hey Cassandra"`` model; NEVER claims ``"Hey Cassandra"`` is
  supported without a validated custom ONNX model + acceptance manifest.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import psutil

from voice.types import (
    DEFAULT_VAD_THRESHOLD,
    FRAME_SAMPLES_16K,
    PLACEHOLDER_MODEL_ID,
    PLACEHOLDER_WAKE_PHRASE,
    TARGET_SAMPLE_RATE,
    TARGET_WAKE_PHRASE,
    WakeWordState,
)
from voice.vad import ensure_openwakeword_silero_vad_available

logger = logging.getLogger("cassandra.voice.engine")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OWW_MODELS_DIR = PROJECT_ROOT / "models" / "voice" / "openwakeword"
DEFAULT_CUSTOM_MODELS_DIR = PROJECT_ROOT / "models" / "voice" / "custom"

PRETRAINED_PLACEHOLDER_CATALOG: dict[str, dict[str, Any]] = {
    "hey_jarvis_v0.1": {
        "filename": "hey_jarvis_v0.1.onnx",
        "active_phrase": PLACEHOLDER_WAKE_PHRASE,
        "is_placeholder_model": True,
        "custom_model_validated": False,
        "license": (
            "openWakeWord code: Apache-2.0; pre-trained weights (hey_jarvis_v0.1.onnx): "
            "CC BY-NC-SA 4.0 (non-commercial placeholder/test model)"
        ),
    },
    "alexa_v0.1": {
        "filename": "alexa_v0.1.onnx",
        "active_phrase": "Alexa",
        "is_placeholder_model": True,
        "custom_model_validated": False,
        "license": (
            "openWakeWord code: Apache-2.0; pre-trained weights (alexa_v0.1.onnx): "
            "CC BY-NC-SA 4.0 (non-commercial placeholder/test model)"
        ),
    },
}


class WakeWordModelError(RuntimeError):
    """Raised when local ONNX wake-word models are missing, invalid, or fail to load."""


@dataclass(frozen=True)
class LoadedWakeWordModelInfo:
    """Metadata for the actively loaded wake-word model."""

    model_id: str
    model_path: Path
    melspec_path: Path
    embedding_path: Path
    active_phrase: str
    target_phrase: str
    is_placeholder_model: bool
    custom_model_validated: bool
    model_license: str
    execution_provider: str
    expected_samplerate: int = TARGET_SAMPLE_RATE
    expected_frame_samples: int = FRAME_SAMPLES_16K
    init_time_ms: float = 0.0
    onnx_delta_ram_mb: float = 0.0
    vad_enabled: bool = False
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    vad_model_path: Optional[Path] = None
    vad_execution_provider: Optional[str] = None


class WakeWordEngine(ABC):
    """High-level Wake Word lifecycle interface (Voice V0.1 Section 11)."""

    @abstractmethod
    def initialize(self) -> None:
        """Load local wake-word model artifacts and validate runtime readiness."""

    @abstractmethod
    def start(self) -> None:
        """Start continuous local microphone listening and enter STANDBY."""

    @abstractmethod
    def stop(self) -> None:
        """Stop microphone capture cleanly and transition to DISABLED."""

    @abstractmethod
    def set_threshold(self, threshold: float) -> None:
        """Update detection confidence threshold safely without restarting capture."""

    @abstractmethod
    def get_state(self) -> WakeWordState:
        """Return the actual live WakeWordState."""

    @abstractmethod
    def release(self) -> None:
        """Stop capture, release microphone handles, and unload model memory cleanly."""


class WakeWordModelAdapter(ABC):
    """Pluggable wake-word model inference backend (keeps openWakeWord isolated)."""

    @abstractmethod
    def load(self) -> LoadedWakeWordModelInfo:
        """Initialize local inference session(s) on CPU only."""

    @abstractmethod
    def score_frame(self, pcm_16k_int16: np.ndarray) -> tuple[float, float]:
        """Score one 16 kHz mono int16 frame (1280 samples). Returns ``(score, infer_ms)``."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal feature/prediction rolling buffers (prevents repeat triggers)."""

    @abstractmethod
    def unload(self) -> None:
        """Release all model handles and CPU memory cleanly."""

    @property
    @abstractmethod
    def info(self) -> Optional[LoadedWakeWordModelInfo]:
        """Return loaded model metadata, or None if unloaded."""


def resolve_wakeword_model_spec(
    *,
    model_id: str = PLACEHOLDER_MODEL_ID,
    model_path: Optional[str | Path] = None,
    models_dir: Path = DEFAULT_OWW_MODELS_DIR,
    custom_models_dir: Path = DEFAULT_CUSTOM_MODELS_DIR,
) -> dict[str, Any]:
    """Resolve model path, active phrase, and truthful placeholder vs validated custom status.

    Honesty rule (Voice V0.1 Section 4):
    - Never claims ``"Hey Cassandra"`` is active unless a custom ONNX model exists AND its
      companion manifest explicitly records ``validation_passed: true`` with non-synthetic-only
      evaluation evidence.
    """
    melspec = models_dir / "melspectrogram.onnx"
    embedding = models_dir / "embedding_model.onnx"

    if model_path:
        custom_p = Path(model_path)
        if not custom_p.is_absolute():
            custom_p = PROJECT_ROOT / custom_p
        manifest_p = custom_p.with_suffix(".manifest.json")
        manifest: dict[str, Any] = {}
        if manifest_p.exists():
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        validated = bool(
            manifest.get("validation_passed") is True
            and manifest.get("contains_consented_real_audio") is True
            and manifest.get("target_phrase", "").strip().lower() == TARGET_WAKE_PHRASE.lower()
        )
        is_placeholder = not validated
        phrase = (
            TARGET_WAKE_PHRASE
            if validated
            else str(manifest.get("active_phrase") or f"Custom Unvalidated ({custom_p.stem})")
        )
        return {
            "model_id": custom_p.stem,
            "model_path": custom_p,
            "melspec_path": melspec,
            "embedding_path": embedding,
            "active_phrase": phrase,
            "target_phrase": TARGET_WAKE_PHRASE,
            "is_placeholder_model": is_placeholder,
            "custom_model_validated": validated,
            "license": str(
                manifest.get("license")
                or "Custom user-trained ONNX model (Apache-2.0 framework; user owns custom weights)"
            ),
        }

    req_id = (model_id or PLACEHOLDER_MODEL_ID).strip()

    # Check if user requested custom "hey_cassandra" model
    if req_id.lower() in ("hey_cassandra", "hey_cassandra_v0.1"):
        cand = custom_models_dir / "hey_cassandra_v0.1.onnx"
        manifest_p = custom_models_dir / "hey_cassandra_v0.1.manifest.json"
        if cand.exists() and manifest_p.exists():
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                if (
                    manifest.get("validation_passed") is True
                    and manifest.get("contains_consented_real_audio") is True
                ):
                    return {
                        "model_id": "hey_cassandra_v0.1",
                        "model_path": cand,
                        "melspec_path": melspec,
                        "embedding_path": embedding,
                        "active_phrase": TARGET_WAKE_PHRASE,
                        "target_phrase": TARGET_WAKE_PHRASE,
                        "is_placeholder_model": False,
                        "custom_model_validated": True,
                        "license": str(
                            manifest.get("license")
                            or "Custom validated Hey Cassandra ONNX model (owner-trained)"
                        ),
                    }
            except Exception:
                pass
        # Fall back honestly to placeholder model if custom Hey Cassandra is not yet validated
        req_id = PLACEHOLDER_MODEL_ID

    entry = PRETRAINED_PLACEHOLDER_CATALOG.get(req_id) or PRETRAINED_PLACEHOLDER_CATALOG[PLACEHOLDER_MODEL_ID]
    return {
        "model_id": req_id if req_id in PRETRAINED_PLACEHOLDER_CATALOG else PLACEHOLDER_MODEL_ID,
        "model_path": models_dir / entry["filename"],
        "melspec_path": melspec,
        "embedding_path": embedding,
        "active_phrase": entry["active_phrase"],
        "target_phrase": TARGET_WAKE_PHRASE,
        "is_placeholder_model": True,
        "custom_model_validated": False,
        "license": entry["license"],
    }


class OpenWakeWordAdapter(WakeWordModelAdapter):
    """Isolated openWakeWord ONNX CPU-only inference adapter (zero CUDA, zero cloud)."""

    def __init__(
        self,
        *,
        model_id: str = PLACEHOLDER_MODEL_ID,
        model_path: Optional[str | Path] = None,
        models_dir: Path = DEFAULT_OWW_MODELS_DIR,
        custom_models_dir: Path = DEFAULT_CUSTOM_MODELS_DIR,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        ncpu: int = 1,
    ) -> None:
        self._requested_model_id = model_id
        self._requested_model_path = model_path
        self._models_dir = Path(models_dir)
        self._custom_models_dir = Path(custom_models_dir)
        raw_vad = float(vad_threshold)
        self._vad_threshold = 0.0 if raw_vad <= 0.0 else round(max(0.05, min(0.95, raw_vad)), 3)
        self._ncpu = max(1, min(2, int(ncpu)))

        self._oww_model: Any = None
        self._oww_key: Optional[str] = None
        self._info: Optional[LoadedWakeWordModelInfo] = None
        self.last_vad_score: Optional[float] = None
        self.last_vad_infer_ms: float = 0.0

    @property
    def info(self) -> Optional[LoadedWakeWordModelInfo]:
        return self._info

    @property
    def vad_threshold(self) -> float:
        return self._vad_threshold

    def set_vad_threshold(self, vad_threshold: float) -> bool:
        """Update integrated VAD threshold live if VAD session is already loaded.

        Returns True if updated in place, or False if caller must reload (toggling 0 <-> >0).
        """
        raw = float(vad_threshold)
        clamped = 0.0 if raw <= 0.0 else round(max(0.05, min(0.95, raw)), 3)
        was_enabled = self._vad_threshold > 0.0
        now_enabled = clamped > 0.0
        self._vad_threshold = clamped
        if self._oww_model is None:
            return True
        if was_enabled != now_enabled:
            return False
        if now_enabled:
            self._oww_model.vad_threshold = clamped
            if self._info is not None:
                self._info = LoadedWakeWordModelInfo(
                    **{**self._info.__dict__, "vad_threshold": clamped}
                )
        return True

    def load(self) -> LoadedWakeWordModelInfo:
        if self._oww_model is not None and self._info is not None:
            return self._info

        spec = resolve_wakeword_model_spec(
            model_id=self._requested_model_id,
            model_path=self._requested_model_path,
            models_dir=self._models_dir,
            custom_models_dir=self._custom_models_dir,
        )
        melspec_path: Path = spec["melspec_path"]
        embedding_path: Path = spec["embedding_path"]
        ww_path: Path = spec["model_path"]

        for label, p in (
            ("melspectrogram.onnx", melspec_path),
            ("embedding_model.onnx", embedding_path),
            (f"wake-word model ({ww_path.name})", ww_path),
        ):
            if not p.exists() or p.stat().st_size <= 0:
                raise WakeWordModelError(
                    f"Artefak ONNX lokal tidak ditemukan atau kosong: {label} di '{p}'. "
                    "Wake Word berjalan 100% offline dan tidak mengunduh model secara otomatis saat runtime."
                )

        vad_model_path: Optional[Path] = None
        if self._vad_threshold > 0.0:
            try:
                vad_model_path = ensure_openwakeword_silero_vad_available(self._models_dir)
            except FileNotFoundError as exc:
                raise WakeWordModelError(str(exc)) from exc

        proc = psutil.Process()
        rss_before = proc.memory_info().rss / (1024.0 * 1024.0)
        t0 = time.perf_counter()

        try:
            from openwakeword.model import Model as OwwModel

            oww = OwwModel(
                wakeword_models=[str(ww_path)],
                inference_framework="onnx",
                melspec_model_path=str(melspec_path),
                embedding_model_path=str(embedding_path),
                vad_threshold=self._vad_threshold,
                ncpu=self._ncpu,
                device="cpu",
            )
        except Exception as exc:
            raise WakeWordModelError(f"Gagal memuat model openWakeWord ONNX (CPU): {exc}") from exc

        # Strictly verify CPU-only execution provider (NO CUDA / NO Azure / NO GPU allocation!)
        providers_seen: list[str] = []
        for sess in getattr(oww, "models", {}).values():
            if hasattr(sess, "get_providers"):
                provs = list(sess.get_providers())
                providers_seen.extend(provs)
                if "CUDAExecutionProvider" in provs or "TensorrtExecutionProvider" in provs:
                    raise WakeWordModelError(
                        f"Pelanggaran kebijakan CPU-only: ONNX session memakai provider GPU ({provs})."
                    )
        prep = getattr(oww, "preprocessor", None)
        prep_prov = getattr(prep, "onnx_execution_provider", "CPUExecutionProvider")
        if prep_prov != "CPUExecutionProvider":
            raise WakeWordModelError(
                f"Pelanggaran kebijakan CPU-only pada preprocessor ONNX: '{prep_prov}'."
            )

        vad_exec_provider: Optional[str] = None
        if self._vad_threshold > 0.0:
            vad_obj = getattr(oww, "vad", None)
            if vad_obj is None or not hasattr(vad_obj, "model"):
                raise WakeWordModelError(
                    "Integrated Silero VAD openWakeWord gagal diinisialisasi meski vad_threshold > 0."
                )
            vad_provs = list(vad_obj.model.get_providers()) if hasattr(vad_obj.model, "get_providers") else []
            if vad_provs != ["CPUExecutionProvider"]:
                raise WakeWordModelError(
                    f"Pelanggaran kebijakan CPU-only pada integrated Silero VAD: provider aktif={vad_provs}."
                )
            vad_exec_provider = "CPUExecutionProvider"

        keys = list(getattr(oww, "models", {}).keys())
        if not keys:
            raise WakeWordModelError("Model openWakeWord tidak memuat satu pun classifier wake-word.")

        init_ms = (time.perf_counter() - t0) * 1000.0
        rss_after = proc.memory_info().rss / (1024.0 * 1024.0)

        self._oww_model = oww
        self._oww_key = keys[0]
        self.last_vad_score = None
        self.last_vad_infer_ms = 0.0
        self._info = LoadedWakeWordModelInfo(
            model_id=spec["model_id"],
            model_path=ww_path,
            melspec_path=melspec_path,
            embedding_path=embedding_path,
            active_phrase=spec["active_phrase"],
            target_phrase=spec["target_phrase"],
            is_placeholder_model=bool(spec["is_placeholder_model"]),
            custom_model_validated=bool(spec["custom_model_validated"]),
            model_license=spec["license"],
            execution_provider="CPUExecutionProvider",
            expected_samplerate=TARGET_SAMPLE_RATE,
            expected_frame_samples=FRAME_SAMPLES_16K,
            init_time_ms=round(init_ms, 2),
            onnx_delta_ram_mb=round(max(0.0, rss_after - rss_before), 2),
            vad_enabled=(self._vad_threshold > 0.0),
            vad_threshold=self._vad_threshold,
            vad_model_path=vad_model_path,
            vad_execution_provider=vad_exec_provider,
        )
        logger.info(
            "openWakeWord ONNX CPU loaded | model=%s phrase='%s' placeholder=%s vad=%s(thr=%.2f,prov=%s) init=%.1fms delta_ram=%.1fMiB",
            self._info.model_id,
            self._info.active_phrase,
            self._info.is_placeholder_model,
            self._info.vad_enabled,
            self._info.vad_threshold,
            self._info.vad_execution_provider or "disabled",
            self._info.init_time_ms,
            self._info.onnx_delta_ram_mb,
        )
        return self._info

    def score_frame(self, pcm_16k_int16: np.ndarray) -> tuple[float, float]:
        if self._oww_model is None or self._oww_key is None:
            raise WakeWordModelError("Adapter openWakeWord belum diinisialisasi.")
        arr = np.asarray(pcm_16k_int16, dtype=np.int16).ravel()
        t0 = time.perf_counter()
        if self._vad_threshold > 0.0:
            preds, timing_dict = self._oww_model.predict(arr, timing=True)
            vad_s = float((timing_dict.get("models") or {}).get("vad", 0.0))
            self.last_vad_infer_ms = vad_s * 1000.0
            vad_buf = getattr(getattr(self._oww_model, "vad", None), "prediction_buffer", None)
            self.last_vad_score = float(vad_buf[-1]) if vad_buf and len(vad_buf) > 0 else 0.0
        else:
            preds = self._oww_model.predict(arr)
            self.last_vad_infer_ms = 0.0
            self.last_vad_score = None
        infer_ms = (time.perf_counter() - t0) * 1000.0
        raw_score = preds.get(self._oww_key, 0.0) if isinstance(preds, dict) else 0.0
        return float(raw_score), float(infer_ms)

    def reset(self) -> None:
        if self._oww_model is not None:
            try:
                self._oww_model.reset()
            except Exception:
                pass
            vad_obj = getattr(self._oww_model, "vad", None)
            if vad_obj is not None:
                try:
                    vad_obj.reset_states()
                    if hasattr(vad_obj, "prediction_buffer"):
                        vad_obj.prediction_buffer.clear()
                except Exception:
                    pass
        self.last_vad_score = None

    def unload(self) -> None:
        self._oww_model = None
        self._oww_key = None
        self._info = None
        self.last_vad_score = None
        self.last_vad_infer_ms = 0.0
        gc.collect()
