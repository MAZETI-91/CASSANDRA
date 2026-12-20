"""Standalone openWakeWord Silero VAD capability wrapper (CPU-only ONNX, zero duplicate engine).

Preserves ``openwakeword.vad.VAD`` cleanly for future Voice V0.2 speech activity monitoring
and endpointing WITHOUT adding a second VAD implementation or extra dependencies.

Architecture distinction (Task Amendment — OpenWakeWord Built-in VAD):
- In Voice V0.1, integrated ``Model(vad_threshold=...)`` acts ONLY as a wake-word prediction
  filter (suppressing non-speech false activations).
- Full speech endpointing (speech start detection, continuous speech tracking, silence duration
  tracking, end-of-utterance decision, natural pause guard) is intentionally NOT implemented
  here and will build on ``StandaloneSileroVAD`` in the next voice interaction milestone.
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from voice.types import TARGET_SAMPLE_RATE

logger = logging.getLogger("cassandra.voice.vad")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OWW_MODELS_DIR = PROJECT_ROOT / "models" / "voice" / "openwakeword"
SILERO_VAD_FILENAME = "silero_vad.onnx"


def get_openwakeword_package_vad_path() -> Path:
    """Return the exact path where ``openwakeword.vad.VAD()`` expects ``silero_vad.onnx``."""
    import openwakeword

    return Path(openwakeword.__file__).resolve().parent / "resources" / "models" / SILERO_VAD_FILENAME


def is_silero_vad_model_available(models_dir: Path = DEFAULT_OWW_MODELS_DIR) -> bool:
    """Return True if ``silero_vad.onnx`` is available locally offline (repo dir or package dir)."""
    local_p = Path(models_dir) / SILERO_VAD_FILENAME
    if local_p.is_file() and local_p.stat().st_size > 0:
        return True
    try:
        pkg_p = get_openwakeword_package_vad_path()
        return pkg_p.is_file() and pkg_p.stat().st_size > 0
    except Exception:
        return False


def ensure_openwakeword_silero_vad_available(models_dir: Path = DEFAULT_OWW_MODELS_DIR) -> Path:
    """Verify local offline availability of ``silero_vad.onnx`` for both ``Model(vad_threshold=...)`` and ``VAD()``.

    If ``models/voice/openwakeword/silero_vad.onnx`` exists locally while the package's
    ``resources/models/silero_vad.onnx`` copy is missing (e.g., after venv recreation), copies
    the local file offline without any network access. Raises ``FileNotFoundError`` if absent.
    """
    local_p = Path(models_dir) / SILERO_VAD_FILENAME
    pkg_p = get_openwakeword_package_vad_path()

    local_ok = local_p.is_file() and local_p.stat().st_size > 0
    pkg_ok = pkg_p.is_file() and pkg_p.stat().st_size > 0

    if pkg_ok:
        return pkg_p
    if local_ok:
        pkg_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_p, pkg_p)
        logger.info("Synced offline local silero_vad.onnx into openWakeWord resources directory.")
        return pkg_p

    raise FileNotFoundError(
        f"Artefak Silero VAD ONNX lokal tidak ditemukan di '{local_p}' maupun '{pkg_p}'. "
        "VAD openWakeWord berjalan 100% offline dan tidak mengunduh model secara otomatis saat runtime."
    )


class StandaloneSileroVAD:
    """Thin CPU-only facade over ``openwakeword.vad.VAD`` preserved for future speech tracking & endpointing.

    Does NOT create a separate VAD implementation and does NOT implement full end-of-utterance
    endpointing in Voice V0.1.
    """

    def __init__(
        self,
        *,
        models_dir: Path = DEFAULT_OWW_MODELS_DIR,
        model_path: Optional[str | Path] = None,
        n_threads: int = 1,
    ) -> None:
        self._models_dir = Path(models_dir)
        self._requested_model_path = Path(model_path) if model_path is not None else None
        self._n_threads = max(1, min(2, int(n_threads)))
        self._vad: Any = None
        self._resolved_path: Optional[Path] = None
        self._execution_provider: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._vad is not None

    @property
    def execution_provider(self) -> Optional[str]:
        return self._execution_provider

    @property
    def model_path(self) -> Optional[Path]:
        return self._resolved_path

    def load(self) -> str:
        """Load ``openwakeword.vad.VAD`` on ONNX Runtime CPU and verify ``CPUExecutionProvider``."""
        if self._vad is not None and self._execution_provider is not None:
            return self._execution_provider

        if self._requested_model_path is not None:
            resolved = self._requested_model_path
            if not resolved.is_file() or resolved.stat().st_size <= 0:
                raise FileNotFoundError(f"Model silero_vad.onnx tidak ditemukan di '{resolved}'.")
        else:
            resolved = ensure_openwakeword_silero_vad_available(self._models_dir)

        from openwakeword.vad import VAD as OwwVAD

        vad = OwwVAD(model_path=str(resolved), n_threads=self._n_threads)
        providers = list(vad.model.get_providers()) if hasattr(vad, "model") and hasattr(vad.model, "get_providers") else []
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError(
                f"Pelanggaran kebijakan CPU-only pada Silero VAD: provider aktif={providers}."
            )

        self._vad = vad
        self._resolved_path = resolved
        self._execution_provider = "CPUExecutionProvider"
        return self._execution_provider

    def score_frame(self, pcm_16k_int16: np.ndarray, *, frame_size: int = 640) -> tuple[float, float]:
        """Compute Silero speech-activity probability for one 16 kHz mono int16 frame.

        Returns ``(speech_probability, infer_ms)``.
        """
        if self._vad is None:
            self.load()
        arr = np.asarray(pcm_16k_int16, dtype=np.int16).ravel()
        if arr.size == 0:
            return 0.0, 0.0
        # openWakeWord VAD expects frame length divisible by frame_size (e.g. 1280 = 2 * 640)
        fs = max(160, int(frame_size))
        rem = int(arr.size) % fs
        if rem != 0:
            arr = np.pad(arr, (0, fs - rem), mode="constant")
        t0 = time.perf_counter()
        score = float(self._vad.predict(arr, frame_size=fs))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return score, infer_ms

    def reset(self) -> None:
        if self._vad is not None:
            self._vad.reset_states()
            if hasattr(self._vad, "prediction_buffer"):
                self._vad.prediction_buffer.clear()

    def unload(self) -> None:
        self._vad = None
        self._execution_provider = None

    @staticmethod
    def expected_samplerate() -> int:
        return TARGET_SAMPLE_RATE
