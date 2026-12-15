"""Lazy, single-instance CUDA model loader for CASSANDRA.

Retained for pluggable backend compatibility and memory measurement utilities.
Defaults to Qwen/Qwen3.5-4B, enforces drive-D Hugging Face caching via HF_HOME,
prevents duplicate simultaneous loads, measures real RAM and VRAM before/after
loading, and supports clean model unloading.
"""

from __future__ import annotations

import ctypes
import gc
import inspect
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-4B"
DEFAULT_HF_CACHE_DIR = r"D:\Experiment Area\cache\huggingface"
DEFAULT_DTYPE = "float16"


class ModelState(str, Enum):
    """Lifecycle states of the local language model."""

    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


class ModelLoaderError(RuntimeError):
    """Base error raised when model setup or loading fails."""


class CudaUnavailableError(ModelLoaderError):
    """Raised when CUDA is required but unavailable (no silent CPU fallback)."""


class ModelOOMError(ModelLoaderError):
    """Raised when loading the model exceeds available GPU VRAM."""


class AdapterLoadError(ModelLoaderError):
    """Raised when loading a configured LoRA adapter fails."""


@dataclass(frozen=True)
class SwitchResult:
    """Outcome of a single-model switch operation with automatic fallback."""

    success: bool
    active_model_id: str
    previous_model_id: str
    fell_back: bool
    loaded_now: bool
    message: str
    error: Optional[str] = None
    telemetry: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class MemorySnapshot:
    """Measured system RAM and GPU VRAM snapshot at a point in time."""

    ram_total_mb: Optional[float]
    ram_available_mb: Optional[float]
    ram_used_mb: Optional[float]
    vram_total_mb: Optional[float]
    vram_free_mb: Optional[float]
    vram_allocated_mb: Optional[float]
    vram_reserved_mb: Optional[float]
    vram_peak_allocated_mb: Optional[float]


@dataclass(frozen=True)
class LoadMetrics:
    """Measured metrics collected during local model loading."""

    model_id: str
    device: str
    dtype: str
    hf_cache_dir: str
    load_duration_ms: float
    before: MemorySnapshot
    after: MemorySnapshot


def _measure_windows_ram_mb() -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Measure total, available, and used system RAM via Win32 GlobalMemoryStatusEx."""
    if os.name != "nt":
        return None, None, None
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(mem)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return None, None, None
        total_mb = mem.ullTotalPhys / (1024**2)
        avail_mb = mem.ullAvailPhys / (1024**2)
        used_mb = total_mb - avail_mb
        return round(total_mb, 2), round(avail_mb, 2), round(used_mb, 2)
    except Exception:
        return None, None, None


def measure_memory_snapshot(
    torch_module: Any = None,
    *,
    allow_import: bool = True,
) -> MemorySnapshot:
    """Capture actual RAM and CUDA VRAM measurements (never estimates)."""
    ram_total, ram_avail, ram_used = _measure_windows_ram_mb()

    vram_total = None
    vram_free = None
    vram_alloc = None
    vram_reserved = None
    vram_peak = None

    if torch_module is None:
        torch_module = sys.modules.get("torch")
        if torch_module is None and allow_import:
            try:
                import torch as _torch

                torch_module = _torch
            except ImportError:
                torch_module = None

    if torch_module is not None and hasattr(torch_module, "cuda"):
        try:
            if torch_module.cuda.is_available():
                free_bytes, total_bytes = torch_module.cuda.mem_get_info()
                vram_free = round(free_bytes / (1024**2), 2)
                vram_total = round(total_bytes / (1024**2), 2)
                vram_alloc = round(
                    torch_module.cuda.memory_allocated() / (1024**2), 2
                )
                vram_reserved = round(
                    torch_module.cuda.memory_reserved() / (1024**2), 2
                )
                vram_peak = round(
                    torch_module.cuda.max_memory_allocated() / (1024**2), 2
                )
        except Exception as exc:
            logger.debug("Unable to query CUDA memory stats: %s", exc)

    return MemorySnapshot(
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        ram_used_mb=ram_used,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        vram_allocated_mb=vram_alloc,
        vram_reserved_mb=vram_reserved,
        vram_peak_allocated_mb=vram_peak,
    )


def _is_cuda_oom_exception(exc: BaseException, torch_module: Any = None) -> bool:
    """Detect PyTorch CUDA Out-Of-Memory errors safely across versions."""
    if torch_module is not None and hasattr(torch_module, "cuda"):
        oom_cls = getattr(torch_module.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    if torch_module is not None:
        oom_cls_root = getattr(torch_module, "OutOfMemoryError", None)
        if oom_cls_root is not None and isinstance(exc, oom_cls_root):
            return True
    return "out of memory" in str(exc).lower()


class ModelLoader:
    """Thread-safe lazy singleton loader for local Qwen3.5 + optional LoRA adapter."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        hf_cache_dir: str = DEFAULT_HF_CACHE_DIR,
        dtype_name: str = DEFAULT_DTYPE,
        local_files_only: bool = False,
        torch_module: Any = None,
        tokenizer_loader: Optional[Callable[..., Any]] = None,
        model_loader_fn: Optional[Callable[..., Any]] = None,
        registry_model_id: Optional[str] = None,
        adapter_path: Optional[str | Path] = None,
        adapter_sha256: Optional[str] = None,
        adapter_loader_fn: Optional[Callable[[Any, str], Any]] = None,
        project_root: Optional[Path] = None,
        min_free_ram_mb: float = 256.0,
        min_free_vram_mb: float = 1400.0,
    ) -> None:
        self._model_id = model_id
        self._registry_model_id: Optional[str] = (
            (registry_model_id or "").strip() or None
        )
        self._adapter_path: Optional[str] = (
            str(adapter_path).strip() if adapter_path is not None and str(adapter_path).strip() else None
        )
        self._adapter_sha256: Optional[str] = (
            (adapter_sha256 or "").strip() or None
        )
        self._project_root = project_root or Path(__file__).resolve().parent.parent
        self._hf_cache_dir = Path(hf_cache_dir)
        self._dtype_name = dtype_name.lower()
        self._local_files_only = bool(local_files_only)
        self._min_free_ram_mb = float(min_free_ram_mb)
        self._min_free_vram_mb = float(min_free_vram_mb)

        # Optional test-injection hooks
        self._injected_torch = torch_module
        self._tokenizer_loader = tokenizer_loader
        self._model_loader_fn = model_loader_fn
        self._adapter_loader_fn = adapter_loader_fn

        self._lock = threading.RLock()
        self._state: ModelState = ModelState.UNLOADED
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cuda:0"
        self._last_error: Optional[str] = None
        self._last_load_metrics: Optional[LoadMetrics] = None
        self._load_count: int = 0

    @classmethod
    def from_config(cls, config: Optional[dict[str, Any]] = None) -> "ModelLoader":
        """Instantiate ModelLoader from app_config.json dictionary."""
        cfg = config or {}
        model_cfg = cfg.get("model", {})
        reg_cfg = cfg.get("model_registry", {})
        paths_cfg = cfg.get("paths", {})
        return cls(
            model_id=str(model_cfg.get("model_id", DEFAULT_MODEL_ID)),
            hf_cache_dir=str(
                paths_cfg.get("hf_cache_dir", DEFAULT_HF_CACHE_DIR)
            ),
            dtype_name=str(model_cfg.get("dtype", DEFAULT_DTYPE)),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
            min_free_ram_mb=float(reg_cfg.get("min_free_ram_mb", 256.0)),
            min_free_vram_mb=float(reg_cfg.get("min_free_vram_mb", 1400.0)),
        )

    @property
    def model_id(self) -> str:
        """Base Hugging Face model identifier (preserved for M2 compatibility)."""
        return self._model_id

    @property
    def active_model_id(self) -> str:
        """Registry model_id if configured, otherwise base model_id."""
        return self._registry_model_id or self._model_id

    @property
    def adapter_path(self) -> Optional[str]:
        return self._adapter_path

    @property
    def adapter_sha256(self) -> Optional[str]:
        return self._adapter_sha256

    def configure_version(
        self,
        *,
        registry_model_id: str,
        base_model: str,
        adapter_path: Optional[str | Path] = None,
        adapter_sha256: Optional[str] = None,
    ) -> None:
        """Configure active model spec lazily without loading weights yet."""
        with self._lock:
            self._registry_model_id = registry_model_id.strip()
            self._model_id = base_model.strip()
            self._adapter_path = (
                str(adapter_path).strip()
                if adapter_path is not None and str(adapter_path).strip()
                else None
            )
            self._adapter_sha256 = (adapter_sha256 or "").strip() or None

    @property
    def hf_cache_dir(self) -> Path:
        return self._hf_cache_dir

    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def is_loaded(self) -> bool:
        return (
            self._state == ModelState.READY
            and self._model is not None
            and self._tokenizer is not None
        )

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype_name(self) -> str:
        return self._dtype_name

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def last_load_metrics(self) -> Optional[LoadMetrics]:
        return self._last_load_metrics

    @property
    def load_count(self) -> int:
        """Number of times underlying model weights were actually loaded."""
        return self._load_count

    def status_summary(self) -> dict[str, Any]:
        """Return observable loader status metadata."""
        return {
            "state": self._state.value,
            "is_loaded": self.is_loaded,
            "model_id": self._model_id,
            "active_model_id": self.active_model_id,
            "adapter_path": self._adapter_path,
            "adapter_sha256": self._adapter_sha256,
            "device": self._device,
            "dtype": self._dtype_name,
            "hf_cache_dir": str(self._hf_cache_dir),
            "load_count": self._load_count,
            "last_error": self._last_error,
        }

    def _get_torch(self) -> Any:
        if self._injected_torch is not None:
            return self._injected_torch
        try:
            import torch

            return torch
        except ImportError as exc:
            raise ModelLoaderError(
                "PyTorch belum terpasang di lingkungan .venv proyek."
            ) from exc

    def _configure_hf_cache(self) -> None:
        """Direct Hugging Face downloads and cache strictly to drive D:."""
        self._hf_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(self._hf_cache_dir)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self._hf_cache_dir / "hub")

    def _resolve_dtype(self, torch_module: Any) -> Any:
        """Resolve requested precision, defaulting to FP16."""
        if self._dtype_name == "float16":
            return torch_module.float16
        if self._dtype_name == "bfloat16":
            if (
                hasattr(torch_module.cuda, "is_bf16_supported")
                and torch_module.cuda.is_bf16_supported()
            ):
                return torch_module.bfloat16
            logger.warning("BF16 requested but not supported; falling back to FP16.")
            self._dtype_name = "float16"
            return torch_module.float16
        if self._dtype_name == "float32":
            return torch_module.float32
        raise ValueError(f"Unsupported dtype: {self._dtype_name}")

    def verify_cuda(self) -> dict[str, Any]:
        """Verify CUDA availability strictly; raise CudaUnavailableError if absent."""
        torch_module = self._get_torch()
        if not hasattr(torch_module, "cuda") or not torch_module.cuda.is_available():
            raise CudaUnavailableError(
                "GPU CUDA tidak terdeteksi oleh PyTorch. Inferensi CPU otomatis "
                "dinonaktifkan untuk menjaga performa dan memori."
            )
        device_name = torch_module.cuda.get_device_name(0)
        free_b, total_b = torch_module.cuda.mem_get_info(0)
        bf16 = bool(
            hasattr(torch_module.cuda, "is_bf16_supported")
            and torch_module.cuda.is_bf16_supported()
        )
        return {
            "torch_version": getattr(torch_module, "__version__", "unknown"),
            "cuda_version": getattr(
                getattr(torch_module, "version", None), "cuda", "unknown"
            ),
            "device_name": device_name,
            "vram_total_mb": round(total_b / (1024**2), 2),
            "vram_free_mb": round(free_b / (1024**2), 2),
            "bf16_supported": bf16,
        }

    def load(self) -> tuple[Any, Any]:
        """Lazily load and cache exactly one (model, tokenizer) pair on CUDA."""
        # Fast path without lock if already loaded
        if self.is_loaded:
            return self._model, self._tokenizer

        with self._lock:
            if self.is_loaded:
                return self._model, self._tokenizer

            self._state = ModelState.LOADING
            self._last_error = None
            torch_module = self._get_torch()

            try:
                cuda_info = self.verify_cuda()
                self._configure_hf_cache()
                torch_dtype = self._resolve_dtype(torch_module)

                before_snapshot = measure_memory_snapshot(torch_module)
                if hasattr(torch_module.cuda, "reset_peak_memory_stats"):
                    torch_module.cuda.reset_peak_memory_stats()

                logger.info(
                    "Loading local model '%s' on %s (%s) with HF_HOME=%s",
                    self._model_id,
                    cuda_info["device_name"],
                    self._dtype_name,
                    self._hf_cache_dir,
                )
                start_ts = time.perf_counter()

                if self._tokenizer_loader is not None:
                    tokenizer = self._tokenizer_loader(
                        self._model_id,
                        cache_dir=str(self._hf_cache_dir / "hub"),
                        local_files_only=self._local_files_only,
                    )
                else:
                    from transformers import AutoTokenizer

                    hub_cache = str(self._hf_cache_dir / "hub")
                    try:
                        tokenizer = AutoTokenizer.from_pretrained(
                            self._model_id,
                            cache_dir=hub_cache,
                            local_files_only=True,
                        )
                    except OSError:
                        if self._local_files_only:
                            raise
                        tokenizer = AutoTokenizer.from_pretrained(
                            self._model_id,
                            cache_dir=hub_cache,
                            local_files_only=False,
                        )

                if self._model_loader_fn is not None:
                    model = self._model_loader_fn(
                        self._model_id,
                        dtype=torch_dtype,
                        cache_dir=str(self._hf_cache_dir / "hub"),
                        local_files_only=self._local_files_only,
                    )
                else:
                    import transformers as _transformers
                    from transformers import AutoModelForCausalLM

                    hub_cache = str(self._hf_cache_dir / "hub")
                    load_kwargs: dict[str, Any] = {
                        "cache_dir": hub_cache,
                        "low_cpu_mem_usage": True,
                    }
                    # Transformers >= 4.56 prefers `dtype`; older 4.51–4.55 use `torch_dtype`
                    tf_ver = tuple(
                        int(part)
                        for part in getattr(_transformers, "__version__", "4.51.0").split(".")[:2]
                        if part.isdigit()
                    )
                    if tf_ver >= (4, 56):
                        load_kwargs["dtype"] = torch_dtype
                    else:
                        load_kwargs["torch_dtype"] = torch_dtype

                    try:
                        model = AutoModelForCausalLM.from_pretrained(
                            self._model_id,
                            local_files_only=True,
                            **load_kwargs,
                        )
                    except OSError:
                        if self._local_files_only:
                            raise
                        model = AutoModelForCausalLM.from_pretrained(
                            self._model_id,
                            local_files_only=False,
                            **load_kwargs,
                        )

                if hasattr(model, "to"):
                    model = model.to(self._device)

                # Optional LoRA adapter attachment (kept single-model in VRAM)
                if self._adapter_path:
                    model = self._attach_adapter(model, self._adapter_path)

                if hasattr(model, "eval"):
                    model.eval()

                elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                after_snapshot = measure_memory_snapshot(torch_module)

                self._model = model
                self._tokenizer = tokenizer
                self._state = ModelState.READY
                self._load_count += 1
                self._last_load_metrics = LoadMetrics(
                    model_id=self._model_id,
                    device=self._device,
                    dtype=self._dtype_name,
                    hf_cache_dir=str(self._hf_cache_dir),
                    load_duration_ms=round(elapsed_ms, 2),
                    before=before_snapshot,
                    after=after_snapshot,
                )

                logger.info(
                    "Model '%s' loaded in %.1f ms | VRAM allocated=%.1f MiB, peak=%.1f MiB",
                    self._model_id,
                    elapsed_ms,
                    after_snapshot.vram_allocated_mb or 0.0,
                    after_snapshot.vram_peak_allocated_mb or 0.0,
                )
                return self._model, self._tokenizer

            except CudaUnavailableError as exc:
                self._state = ModelState.ERROR
                self._last_error = str(exc)
                logger.error("CUDA unavailable during model load: %s", exc)
                raise
            except AdapterLoadError as exc:
                self._cleanup_partial(torch_module)
                self._state = ModelState.ERROR
                self._last_error = str(exc)
                logger.error("Adapter load error for '%s': %s", self.active_model_id, exc)
                raise
            except Exception as exc:
                self._cleanup_partial(torch_module)
                self._state = ModelState.ERROR
                if _is_cuda_oom_exception(exc, torch_module):
                    msg = (
                        "Memori GPU (VRAM) tidak mencukupi untuk memuat model lokal. "
                        "Tutup aplikasi berat lain yang memakai GPU lalu coba lagi."
                    )
                    self._last_error = msg
                    logger.error("CUDA OOM while loading '%s': %s", self._model_id, exc)
                    raise ModelOOMError(msg) from exc

                msg = f"Gagal memuat model lokal '{self._model_id}': {exc}"
                self._last_error = msg
                logger.error(msg)
                raise ModelLoaderError(msg) from exc

    def _attach_adapter(self, base_model: Any, adapter_path: str) -> Any:
        """Attach a local LoRA adapter cleanly without crashing the app."""
        p = Path(adapter_path)
        resolved = p if p.is_absolute() else (self._project_root / p)

        if self._adapter_loader_fn is not None:
            try:
                return self._adapter_loader_fn(base_model, str(resolved))
            except Exception as exc:
                raise AdapterLoadError(
                    f"Gagal memuat adapter '{adapter_path}': {exc}"
                ) from exc

        if not resolved.exists():
            raise AdapterLoadError(
                f"Folder atau file adapter tidak ditemukan di '{resolved}'. "
                "Pastikan file adapter LoRA sudah ditempatkan di folder tersebut."
            )

        try:
            from peft import PeftModel
        except ImportError as exc:
            raise AdapterLoadError(
                "Paket 'peft' belum terpasang di .venv sehingga adapter LoRA belum "
                "dapat dimuat. Pasang dengan: pip install --cache-dir "
                "\"D:\\Experiment Area\\cache\\pip\" peft"
            ) from exc

        try:
            adapted = PeftModel.from_pretrained(
                base_model,
                str(resolved),
                is_trainable=False,
            )
            if hasattr(adapted, "to"):
                adapted = adapted.to(self._device)
            return adapted
        except Exception as exc:
            raise AdapterLoadError(
                f"Gagal memasang LoRA adapter dari '{resolved}': {exc}"
            ) from exc

    def _check_memory_headroom(self, torch_module: Any) -> Optional[str]:
        """Verify reasonable RAM/VRAM headroom before loading a new model."""
        snap = measure_memory_snapshot(torch_module)
        if (
            snap.vram_free_mb is not None
            and snap.vram_free_mb < self._min_free_vram_mb
        ):
            return (
                f"VRAM bebas tidak mencukupi ({snap.vram_free_mb:.0f} MiB bebas, "
                f"minimum disarankan {self._min_free_vram_mb:.0f} MiB)."
            )
        if (
            snap.ram_available_mb is not None
            and snap.ram_available_mb < self._min_free_ram_mb
        ):
            return (
                f"RAM sistem bebas sangat rendah ({snap.ram_available_mb:.0f} MiB bebas, "
                f"minimum disarankan {self._min_free_ram_mb:.0f} MiB)."
            )
        return None

    def switch_model(
        self,
        *,
        target_model_id: str,
        target_base_model: str,
        target_adapter_path: Optional[str | Path] = None,
        target_adapter_sha256: Optional[str] = None,
        fallback_model_id: Optional[str] = None,
        fallback_base_model: Optional[str] = None,
        fallback_adapter_path: Optional[str | Path] = None,
        fallback_adapter_sha256: Optional[str] = None,
        load_now: bool = True,
    ) -> SwitchResult:
        """Safely switch active model with unload-first & automatic fallback.

        Guarantees at most ONE model is ever resident on the RTX 3050 6 GB GPU.
        """
        with self._lock:
            prev_id = self.active_model_id
            prev_base = self._model_id
            prev_adapter = self._adapter_path
            prev_sha = self._adapter_sha256
            was_loaded = self.is_loaded

            clean_target_id = target_model_id.strip()
            clean_target_base = target_base_model.strip()
            clean_target_adapter = (
                str(target_adapter_path).strip()
                if target_adapter_path is not None and str(target_adapter_path).strip()
                else None
            )
            clean_target_sha = (target_adapter_sha256 or "").strip() or None

            # No-op if switching to the exact same already-loaded model
            if (
                clean_target_id == prev_id
                and clean_target_base == prev_base
                and clean_target_adapter == prev_adapter
                and (not load_now or was_loaded)
            ):
                return SwitchResult(
                    success=True,
                    active_model_id=prev_id,
                    previous_model_id=prev_id,
                    fell_back=False,
                    loaded_now=was_loaded,
                    message=f"Model '{prev_id}' sudah aktif.",
                )

            # 1. Always unload previous model FIRST so two models never coexist in VRAM
            if was_loaded or self._model is not None:
                self.unload()

            # 2. Check reasonable RAM/VRAM availability before loading new weights
            if load_now:
                try:
                    torch_mod = self._get_torch()
                    headroom_err = self._check_memory_headroom(torch_mod)
                except ModelLoaderError:
                    headroom_err = None
            else:
                headroom_err = None

            # 3. Apply target model spec and attempt load if requested
            self.configure_version(
                registry_model_id=clean_target_id,
                base_model=clean_target_base,
                adapter_path=clean_target_adapter,
                adapter_sha256=clean_target_sha,
            )

            try:
                if headroom_err is not None:
                    raise ModelOOMError(headroom_err)
                if load_now:
                    self.load()
                return SwitchResult(
                    success=True,
                    active_model_id=self.active_model_id,
                    previous_model_id=prev_id,
                    fell_back=False,
                    loaded_now=self.is_loaded,
                    message=f"Berhasil beralih ke model '{self.active_model_id}'.",
                )
            except Exception as exc:
                err_msg = str(exc)
                logger.warning(
                    "Switch to '%s' failed (%s); falling back safely.",
                    clean_target_id,
                    err_msg,
                )
                self.unload()

                # 4. Restore previous working spec (or explicit stable fallback)
                restore_id = prev_id
                restore_base = prev_base
                restore_adapter = prev_adapter
                restore_sha = prev_sha

                if restore_id == clean_target_id and fallback_model_id:
                    restore_id = fallback_model_id
                    restore_base = fallback_base_model or DEFAULT_MODEL_ID
                    restore_adapter = (
                        str(fallback_adapter_path).strip()
                        if fallback_adapter_path
                        else None
                    )
                    restore_sha = fallback_adapter_sha256

                self.configure_version(
                    registry_model_id=restore_id,
                    base_model=restore_base,
                    adapter_path=restore_adapter,
                    adapter_sha256=restore_sha,
                )

                # If previous model was loaded before switch, try restoring it quietly
                if was_loaded and load_now:
                    try:
                        self.load()
                    except Exception as fb_exc:
                        logger.warning(
                            "Could not eagerly reload fallback model '%s': %s",
                            restore_id,
                            fb_exc,
                        )
                        self._state = ModelState.UNLOADED

                return SwitchResult(
                    success=False,
                    active_model_id=self.active_model_id,
                    previous_model_id=prev_id,
                    fell_back=True,
                    loaded_now=self.is_loaded,
                    message=(
                        f"Gagal memuat '{clean_target_id}'. "
                        f"Kembali otomatis ke model stabil '{self.active_model_id}'."
                    ),
                    error=err_msg,
                )

    def _cleanup_partial(self, torch_module: Any) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        if torch_module is not None and hasattr(torch_module, "cuda"):
            try:
                if torch_module.cuda.is_available():
                    torch_module.cuda.empty_cache()
                    if hasattr(torch_module.cuda, "ipc_collect"):
                        torch_module.cuda.ipc_collect()
            except Exception:
                pass

    def unload(self) -> MemorySnapshot:
        """Safely release model weights and free GPU VRAM."""
        with self._lock:
            was_loaded = self._model is not None or self._tokenizer is not None
            torch_module = self._injected_torch or sys.modules.get("torch")
            if torch_module is None and was_loaded:
                try:
                    torch_module = self._get_torch()
                except ModelLoaderError:
                    torch_module = None

            self._cleanup_partial(torch_module)
            self._state = ModelState.UNLOADED
            self._last_error = None
            snapshot = measure_memory_snapshot(torch_module, allow_import=False)
            if was_loaded:
                logger.info(
                    "Model '%s' unloaded | VRAM allocated=%.1f MiB, free=%.1f MiB",
                    self._model_id,
                    snapshot.vram_allocated_mb or 0.0,
                    snapshot.vram_free_mb or 0.0,
                )
            return snapshot


_SHARED_LOCK = threading.Lock()
_SHARED_LOADER: Optional[ModelLoader] = None


def get_shared_model_loader(
    config: Optional[dict[str, Any]] = None,
) -> ModelLoader:
    """Return the single process-wide ModelLoader instance."""
    global _SHARED_LOADER
    with _SHARED_LOCK:
        if _SHARED_LOADER is None:
            _SHARED_LOADER = ModelLoader.from_config(config)
        return _SHARED_LOADER


def reset_shared_model_loader() -> None:
    """Unload and reset the shared singleton loader (used on shutdown or tests)."""
    global _SHARED_LOADER
    with _SHARED_LOCK:
        if _SHARED_LOADER is not None:
            _SHARED_LOADER.unload()
            _SHARED_LOADER = None
