"""Non-blocking 8-stage startup & model preloading pipeline for CASSANDRA (M5.2).

Prepares the local Qwen3.5-4B Q4_K_M runtime (llama.cpp CUDA), validates model
and server readiness, executes ONE silent warm-up inference, loads lightweight
personal memory context, and generates ONE dynamic session-opening greeting
BEFORE enabling interactive chat.

Concurrency & Safety Guarantees:
- Runs strictly on a dedicated native CPython ``threading.Thread`` (NEVER Qt
  ``QThread``) to avoid Python 3.13 + PySide6 + CUDA thread-state crashes.
- Communicates with the PySide6 UI exclusively through queued Qt signals.
- Never fabricates progress percentages; reports real stage transitions and
  actual measured timings in milliseconds.
- Stops any partially started ``llama-server`` cleanly on failure, retry, or
  early application shutdown — preventing duplicate or orphan processes.
- Warm-up inference is minimal, silent, executed at most once per startup, and
  NEVER added to chat history, personal memory, or UI messages.
- The pipeline prepares the conversation it is constructed with: the device owner's.
  Nothing waits for a person to choose who they are (M5.6).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, Signal

from continual_learning.memory.memory_manager import (
    MemoryManager,
    verify_database_integrity,
)
from continual_learning.user_profiles import ConversationSession
from core.adaptive_greeting import AdaptiveGreetingEngine, GreetingResult
from core.backends.base_backend import BackendCancelledError, BackendGenerateRequest
from core.backends.llama_cpp_backend import query_nvidia_smi_vram_mb
from core.llama_server_manager import (
    LlamaServerConfigError,
    LlamaServerStartupError,
    LlamaServerTimeoutError,
)
from core.model_loader import ModelLoaderError, ModelOOMError, measure_memory_snapshot

logger = logging.getLogger(__name__)


class StartupStage(str, Enum):
    """Exact 8 sequential stages of CASSANDRA's M5.2 startup lifecycle."""

    APP_INIT = "APP_INIT"
    MODEL_VALIDATION = "MODEL_VALIDATION"
    START_RUNTIME = "START_RUNTIME"
    HEALTH_CHECK = "HEALTH_CHECK"
    MODEL_WARMUP = "MODEL_WARMUP"
    MEMORY_INIT = "MEMORY_INIT"
    GENERATE_GREETING = "GENERATE_GREETING"
    APP_READY = "APP_READY"


STARTUP_STAGE_SEQUENCE: tuple[tuple[StartupStage, str], ...] = (
    (StartupStage.APP_INIT, "Menyiapkan ruang percakapan..."),
    (StartupStage.MODEL_VALIDATION, "Memeriksa model AI lokal..."),
    (StartupStage.START_RUNTIME, "Membangunkan kecerdasan CASSANDRA..."),
    (StartupStage.HEALTH_CHECK, "Memastikan mesin AI siap merespons..."),
    (StartupStage.MODEL_WARMUP, "Melakukan pemanasan awal model..."),
    (StartupStage.MEMORY_INIT, "Menyiapkan ingatan personal..."),
    (StartupStage.GENERATE_GREETING, "Menyusun sapaan untukmu..."),
    (StartupStage.APP_READY, "CASSANDRA siap menemanimu."),
)

TOTAL_STARTUP_STAGES: int = len(STARTUP_STAGE_SEQUENCE)


@dataclass(frozen=True)
class StartupResult:
    """Measured telemetry and prepared session artifacts returned upon APP_READY."""

    success: bool
    model_id: str
    runtime_backend: str
    total_startup_ms: float
    stage_timings_ms: dict[str, float]
    warmup_performed: bool
    warmup_latency_ms: float
    greeting_result: Optional[GreetingResult]
    gpu_detected: bool
    offloaded_layers: Optional[int]
    total_layers: Optional[int]
    worker_thread_id: int
    preferred_name: Optional[str] = None
    greeting_safe_thread_count: int = 0
    retired_stale_threads: int = 0
    fallback_notice: Optional[str] = None


class StartupStageError(RuntimeError):
    """Classified startup failure carrying user-friendly text and error category."""

    def __init__(self, category: str, user_message: str, technical_detail: str = "") -> None:
        super().__init__(user_message)
        self.category = category
        self.user_message = user_message
        self.technical_detail = technical_detail or user_message


class StartupManager(QObject):
    """Orchestrates CASSANDRA's 8-stage non-blocking startup on a native Python thread."""

    # (stage_index_1_based, total_stages, stage_code, status_message_id)
    stage_changed = Signal(int, int, str, str)
    startup_succeeded = Signal(object)  # StartupResult
    # (user_friendly_message, error_category, diagnostics_text)
    startup_failed = Signal(str, str, str)

    def __init__(
        self,
        *,
        engine: Any,
        memory_manager: MemoryManager,
        greeting_engine: AdaptiveGreetingEngine,
        session: ConversationSession,
        config: Optional[dict[str, Any]] = None,
        project_root: Optional[Path] = None,
        gpu_probe: Optional[Callable[[], tuple[Optional[float], Optional[float], Optional[float]]]] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._memory_manager = memory_manager
        self._greeting_engine = greeting_engine
        self._session = session
        self._config = config or {}
        self._project_root = project_root or Path(__file__).resolve().parent.parent
        self._gpu_probe = gpu_probe or query_nvidia_smi_vram_mb

        startup_cfg = (
            self._config.get("startup", {})
            if isinstance(self._config.get("startup"), dict)
            else {}
        )
        self._warmup_max_tokens = max(4, min(16, int(startup_cfg.get("warmup_max_tokens", 8))))
        self._dynamic_greeting_enabled = bool(startup_cfg.get("dynamic_greeting_enabled", True))
        self._stale_thread_days = max(7, int(startup_cfg.get("stale_thread_retire_days", 21)))

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._ready = False
        self._warmup_count = 0
        self._last_result: Optional[StartupResult] = None
        self._last_stage: StartupStage = StartupStage.APP_INIT
        self._attempt_count = 0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def warmup_count(self) -> int:
        return self._warmup_count

    @property
    def last_result(self) -> Optional[StartupResult]:
        return self._last_result

    @property
    def attempt_count(self) -> int:
        return self._attempt_count

    def start(self) -> bool:
        """Start the 8-stage initialization pipeline on a background Python thread."""
        with self._lock:
            if self._running:
                return False
            self._running = True
            self._ready = False
            self._cancel_event.clear()
            self._attempt_count += 1
            attempt_no = self._attempt_count
            self._thread = threading.Thread(
                target=self._run_pipeline,
                args=(attempt_no,),
                name=f"CassandraStartupThread-{attempt_no}",
                daemon=True,
            )
            self._thread.start()
            return True

    def retry(self) -> bool:
        """Cleanly stop any partial runtime state and restart the startup sequence."""
        self.cancel_and_cleanup(stop_runtime=True, timeout_s=5.0)
        return self.start()

    def cancel_and_cleanup(
        self,
        *,
        stop_runtime: bool = True,
        timeout_s: float = 5.0,
    ) -> None:
        """Cancel an in-flight startup cleanly and prevent orphan llama-server processes."""
        self._cancel_event.set()
        thread_ref: Optional[threading.Thread]
        with self._lock:
            thread_ref = self._thread
        if thread_ref is not None and thread_ref.is_alive():
            if threading.current_thread() is not thread_ref:
                thread_ref.join(timeout=max(0.2, float(timeout_s)))

        if stop_runtime:
            self._safe_stop_partial_runtime()

        with self._lock:
            self._running = False

    def _safe_stop_partial_runtime(self) -> None:
        """Stop any partially started CASSANDRA-owned llama-server safely."""
        try:
            llama = getattr(self._engine, "llama_backend", None)
            if llama is not None and (
                getattr(llama, "is_loaded", False)
                or getattr(getattr(llama, "server_manager", None), "is_process_alive", False)
            ):
                if hasattr(self._engine, "unload_active_model"):
                    self._engine.unload_active_model()
                else:
                    llama.unload()
        except Exception as exc:
            logger.debug("Cleanup of partial startup runtime raised safely: %s", exc)

    def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise BackendCancelledError("Proses startup dibatalkan oleh penutupan aplikasi.")

    def _emit_stage(self, index_1: int, stage: StartupStage, message: str) -> None:
        self._last_stage = stage
        if not self._cancel_event.is_set():
            self.stage_changed.emit(index_1, TOTAL_STARTUP_STAGES, stage.value, message)

    def _collect_diagnostics(
        self,
        *,
        stage: StartupStage,
        category: str,
        error_detail: str,
    ) -> str:
        """Assemble sanitized technical diagnostics (NEVER includes private user data)."""
        lines = [
            f"Tahap gagal     : {stage.value}",
            f"Kategori error  : {category}",
            f"Model aktif     : {getattr(self._engine, 'active_model_id', 'unknown')}",
            f"Backend runtime : {getattr(self._engine, 'active_backend_name', 'unknown')}",
            f"Percobaan ke    : {self._attempt_count}",
            f"Detail teknis   : {error_detail}",
        ]
        try:
            snap = measure_memory_snapshot(allow_import=False)
            if snap.ram_available_mb is not None:
                lines.append(
                    f"RAM bebas       : {snap.ram_available_mb:.0f} MiB / {snap.ram_total_mb or 0:.0f} MiB"
                )
        except Exception:
            pass
        try:
            v_tot, v_used, v_free = self._gpu_probe()
            if v_tot is not None:
                lines.append(
                    f"GPU VRAM        : terpakai {v_used or 0:.0f} MiB, bebas {v_free or 0:.0f} MiB / {v_tot:.0f} MiB"
                )
        except Exception:
            pass

        llama = getattr(self._engine, "llama_backend", None)
        srv_mgr = getattr(llama, "server_manager", None) if llama is not None else None
        if srv_mgr is not None and hasattr(srv_mgr, "recent_log_lines"):
            tail = srv_mgr.recent_log_lines(12)
            if tail:
                lines.append("")
                lines.append("--- Log terakhir llama-server ---")
                lines.extend(tail[-12:])
        return "\n".join(lines)

    def _try_fallback_from_experimental_startup(self, exc: Exception) -> Optional[str]:
        """Automatically fall back to the stable fallback profile (Qwen3.5-4B) when primary/experimental startup fails.

        Prevents locking the owner out on the startup error screen if Gemma Full-VRAM Text
        (e.g., VRAM < 5,200 MiB) or a remembered Hybrid Vision profile cannot pass preflight.
        """
        active_prof = getattr(self._engine, "active_profile", None)
        catalog = getattr(self._engine, "profile_catalog", None)
        if active_prof is None or catalog is None:
            return None
        fb_prof = getattr(catalog, "fallback_profile", None) or getattr(catalog, "production_profile", None)
        if fb_prof is None or fb_prof.model_id == active_prof.model_id:
            return None

        failed_name = str(getattr(active_prof, "display_name", active_prof.model_id))
        short_err = str(exc).split("Cara membebaskan")[0].strip().rstrip(".")
        logger.warning(
            "Startup model '%s' could not load (%s); falling back automatically to '%s'.",
            active_prof.model_id,
            short_err,
            fb_prof.model_id,
        )
        self._safe_stop_partial_runtime()
        self._emit_stage(
            3,
            StartupStage.START_RUNTIME,
            f"RAM/VRAM belum cukup untuk {failed_name} — otomatis memuat {fb_prof.display_name}...",
        )
        fb_ver = fb_prof.to_model_version(active_status=True)
        if hasattr(self._engine, "configure_active_version"):
            self._engine.configure_active_version(fb_ver)
        if hasattr(self._engine, "load_active_model"):
            self._engine.load_active_model()
        else:
            self._engine.model_loader.load()
        return (
            f"Startup otomatis beralih ke {fb_prof.display_name} karena {failed_name} "
            f"belum dapat dimuat ({short_err})."
        )

    def _run_pipeline(self, attempt_no: int) -> None:
        t_start_all = time.perf_counter()
        stage_timings: dict[str, float] = {}
        worker_tid = threading.get_ident()
        gpu_detected = False
        offloaded_layers: Optional[int] = None
        total_layers: Optional[int] = None
        warmup_latency_ms = 0.0
        warmup_performed = False
        greeting_result: Optional[GreetingResult] = None
        preferred_name: Optional[str] = None
        safe_thread_count = 0
        retired_count = 0
        fallback_notice: Optional[str] = None

        try:
            # --- STAGE 1: APP_INIT ---
            t0 = time.perf_counter()
            self._emit_stage(1, StartupStage.APP_INIT, STARTUP_STAGE_SEQUENCE[0][1])
            self._check_cancelled()
            if self._memory_manager.db_path is not None:
                self._memory_manager.db_path.parent.mkdir(parents=True, exist_ok=True)
            stage_timings[StartupStage.APP_INIT.value] = round((time.perf_counter() - t0) * 1000.0, 2)

            # --- STAGE 2: MODEL_VALIDATION ---
            t0 = time.perf_counter()
            self._emit_stage(2, StartupStage.MODEL_VALIDATION, STARTUP_STAGE_SEQUENCE[1][1])
            self._check_cancelled()

            backend_name = str(getattr(self._engine, "active_backend_name", "llama.cpp")).lower()
            llama = getattr(self._engine, "llama_backend", None)

            v_tot, _v_used, _v_free = self._gpu_probe()
            gpu_detected = v_tot is not None and v_tot > 0

            if backend_name == "llama.cpp" and llama is not None:
                srv = llama.server_manager
                if getattr(srv, "_popen_factory", None) is None:
                    bin_path = srv.resolve_path(srv.config.binary_path)
                    mod_path = srv.resolve_path(
                        getattr(llama, "model_path", None) or srv.config.model_path
                    )
                    if not bin_path.is_file():
                        raise StartupStageError(
                            "model_validation_error",
                            "File runtime llama-server.exe tidak ditemukan. Periksa instalasi tools/llama.cpp.",
                            f"Missing binary: {bin_path}",
                        )
                    if not mod_path.is_file():
                        active_prof = getattr(self._engine, "active_profile", None)
                        catalog = getattr(self._engine, "profile_catalog", None)
                        fb_prof = (
                            (getattr(catalog, "fallback_profile", None) or getattr(catalog, "production_profile", None))
                            if catalog is not None
                            else None
                        )
                        if (
                            active_prof is not None
                            and fb_prof is not None
                            and fb_prof.model_id != active_prof.model_id
                        ):
                            self._engine.configure_active_version(
                                fb_prof.to_model_version(active_status=True)
                            )
                            fallback_notice = (
                                f"File model '{active_prof.display_name}' tidak ditemukan — "
                                f"startup otomatis menggunakan {fb_prof.display_name}."
                            )
                            mod_path = srv.resolve_path(
                                getattr(llama, "model_path", None) or srv.config.model_path
                            )
                        if not mod_path.is_file():
                            active_id = str(getattr(self._engine, "active_model_id", "qwen35-4b-q4-k-m"))
                            raise StartupStageError(
                                "model_validation_error",
                                f"File model GGUF untuk '{active_id}' tidak ditemukan di '{mod_path}'.",
                                f"Missing GGUF model: {mod_path}",
                            )
            stage_timings[StartupStage.MODEL_VALIDATION.value] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # --- STAGE 3: START_RUNTIME ---
            t0 = time.perf_counter()
            self._emit_stage(3, StartupStage.START_RUNTIME, STARTUP_STAGE_SEQUENCE[2][1])
            self._check_cancelled()

            try:
                # Guarantee zero duplicate server process on retry:
                # if an unhealthy process is lingering, unload cleanly first.
                if (
                    backend_name == "llama.cpp"
                    and llama is not None
                    and llama.server_manager.is_process_alive
                    and not llama.is_loaded
                ):
                    self._safe_stop_partial_runtime()

                if hasattr(self._engine, "load_active_model"):
                    self._engine.load_active_model()
                else:
                    self._engine.model_loader.load()
            except (LlamaServerConfigError, LlamaServerTimeoutError, LlamaServerStartupError) as exc:
                fb_notice = None
                try:
                    fb_notice = self._try_fallback_from_experimental_startup(exc)
                except Exception as fb_exc:
                    exc = fb_exc  # surface real production fallback failure
                if fb_notice is not None:
                    fallback_notice = fb_notice
                else:
                    msg_low = str(exc).lower()
                    if any(k in msg_low for k in ("oom", "vram", "cuda", "gguf", "arsitektur", "sha-256", "ram")):
                        active_id = str(getattr(self._engine, "active_model_id", "qwen35-4b-q4-k-m"))
                        raise StartupStageError(
                            "model_loading_error",
                            f"Model '{active_id}' gagal dimuat ke GPU/memori: {exc}",
                            str(exc),
                        ) from exc
                    raise StartupStageError(
                        "server_startup_error",
                        f"Mesin lokal llama-server gagal dijalankan: {exc}",
                        str(exc),
                    ) from exc
            except (ModelOOMError, ModelLoaderError) as exc:
                fb_notice = None
                try:
                    fb_notice = self._try_fallback_from_experimental_startup(exc)
                except Exception as fb_exc:
                    exc = fb_exc
                if fb_notice is not None:
                    fallback_notice = fb_notice
                else:
                    raise StartupStageError(
                        "model_loading_error",
                        f"Gagal memuat model AI lokal: {exc}",
                        str(exc),
                    ) from exc

            self._check_cancelled()
            stage_timings[StartupStage.START_RUNTIME.value] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # --- STAGE 4: HEALTH_CHECK ---
            t0 = time.perf_counter()
            self._emit_stage(4, StartupStage.HEALTH_CHECK, STARTUP_STAGE_SEQUENCE[3][1])
            self._check_cancelled()

            if backend_name == "llama.cpp" and llama is not None:
                srv = llama.server_manager
                healthy, reason = srv.check_health(timeout_s=3.0)
                if not healthy:
                    raise StartupStageError(
                        "model_loading_error" if "model" in reason else "server_startup_error",
                        f"Pemeriksaan kesiapan mesin AI belum berhasil ({reason}).",
                        f"Health check returned healthy=False, reason={reason}",
                    )
                offloaded_layers = srv.offloaded_layers
                total_layers = srv.total_layers
            elif not getattr(self._engine, "is_model_loaded", False):
                raise StartupStageError(
                    "model_loading_error",
                    "Model AI lokal belum berstatus aktif setelah tahap pemuatan.",
                    "Engine reported is_model_loaded=False after load_active_model().",
                )

            stage_timings[StartupStage.HEALTH_CHECK.value] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # --- STAGE 5: MODEL_WARMUP (1 minimal silent call, never exposed or saved) ---
            t0 = time.perf_counter()
            self._emit_stage(5, StartupStage.MODEL_WARMUP, STARTUP_STAGE_SEQUENCE[4][1])
            self._check_cancelled()

            if backend_name == "llama.cpp" and llama is not None and hasattr(llama, "generate"):
                try:
                    warmup_req = BackendGenerateRequest(
                        messages=[
                            {"role": "system", "content": "Jawab singkat satu kata: Siap."},
                            {"role": "user", "content": "Tes kesiapan."},
                        ],
                        max_new_tokens=self._warmup_max_tokens,
                        temperature=0.0,
                        top_p=1.0,
                        top_k=1,
                        repetition_penalty=1.0,
                        do_sample=False,
                        enable_thinking=False,
                        thinking_disabled=True,
                        cancel_event=self._cancel_event,
                    )
                    _warmup_resp = llama.generate(warmup_req)
                    warmup_performed = True
                    self._warmup_count += 1
                except BackendCancelledError:
                    raise
                except Exception as exc:
                    raise StartupStageError(
                        "warmup_error",
                        f"Pemanasan awal model gagal diselesaikan: {exc}",
                        f"Warmup error ({type(exc).__name__}): {exc}",
                    ) from exc

            warmup_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            stage_timings[StartupStage.MODEL_WARMUP.value] = warmup_latency_ms

            # --- STAGE 6: MEMORY_INIT (lightweight startup slice of the owner's memory) ---
            session = self._session
            as_speaker = self._memory_manager.profile_context.bound

            t0 = time.perf_counter()
            self._emit_stage(6, StartupStage.MEMORY_INIT, STARTUP_STAGE_SEQUENCE[5][1])
            self._check_cancelled()

            try:
                ok_db, integrity_msg = verify_database_integrity(self._memory_manager.db_path)
                if not ok_db:
                    raise StartupStageError(
                        "memory_init_error",
                        "Pemeriksaan integritas database memori lokal mendeteksi masalah.",
                        f"PRAGMA integrity_check failed: {integrity_msg}",
                    )
                with as_speaker(session.profile_id, session.speaker):
                    self._memory_manager.expire_stale_memories()
                    store = self._memory_manager.longitudinal
                    retired_count = store.retire_stale_threads(
                        max_age_days=self._stale_thread_days
                    )
                    preferred_name = store.get_preferred_addressing_name()
                    safe_thread_count = len(store.list_greeting_safe_threads(limit=3))
            except StartupStageError:
                raise
            except Exception as exc:
                raise StartupStageError(
                    "memory_init_error",
                    f"Gagal menyiapkan database ingatan personal lokal: {exc}",
                    f"Memory init error ({type(exc).__name__}): {exc}",
                ) from exc

            stage_timings[StartupStage.MEMORY_INIT.value] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # --- STAGE 7: GENERATE_GREETING (1 dynamic Qwen3.5 greeting, privacy-safe) ---
            t0 = time.perf_counter()
            self._emit_stage(7, StartupStage.GENERATE_GREETING, STARTUP_STAGE_SEQUENCE[6][1])
            self._check_cancelled()

            with as_speaker(session.profile_id, session.speaker):
                if self._dynamic_greeting_enabled and backend_name == "llama.cpp" and llama is not None:
                    greeting_result = self._greeting_engine.generate_dynamic_llm_greeting(
                        llama,
                        session_id=session.session_id,
                        cancel_event=self._cancel_event,
                        record_timestamp=True,
                    )
                else:
                    greeting_result = self._greeting_engine.generate_greeting(
                        session_id=session.session_id,
                        record_timestamp=True,
                    )

            self._check_cancelled()
            stage_timings[StartupStage.GENERATE_GREETING.value] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # --- STAGE 8: APP_READY ---
            t0 = time.perf_counter()
            self._emit_stage(8, StartupStage.APP_READY, STARTUP_STAGE_SEQUENCE[7][1])
            stage_timings[StartupStage.APP_READY.value] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            total_ms = round((time.perf_counter() - t_start_all) * 1000.0, 2)
            result = StartupResult(
                success=True,
                model_id=str(getattr(self._engine, "active_model_id", "qwen35-4b-q4-k-m")),
                runtime_backend=backend_name,
                total_startup_ms=total_ms,
                stage_timings_ms=stage_timings,
                warmup_performed=warmup_performed,
                warmup_latency_ms=warmup_latency_ms,
                greeting_result=greeting_result,
                gpu_detected=gpu_detected,
                offloaded_layers=offloaded_layers,
                total_layers=total_layers,
                worker_thread_id=worker_tid,
                preferred_name=preferred_name,
                greeting_safe_thread_count=safe_thread_count,
                retired_stale_threads=retired_count,
                fallback_notice=fallback_notice,
            )

            with self._lock:
                self._ready = True
                self._running = False
                self._last_result = result

            logger.info(
                "CASSANDRA startup ready (attempt=%d, total=%.1f ms, warmup=%.1f ms, offload=%s/%s, greeting_mode=%s)",
                attempt_no,
                total_ms,
                warmup_latency_ms,
                offloaded_layers,
                total_layers,
                greeting_result.mode.value if greeting_result else "none",
            )
            if not self._cancel_event.is_set():
                self.startup_succeeded.emit(result)

        except BackendCancelledError:
            logger.info("Startup pipeline attempt %d cancelled cleanly.", attempt_no)
            self._safe_stop_partial_runtime()
            with self._lock:
                self._running = False
                self._ready = False
        except StartupStageError as exc:
            logger.error(
                "Startup failed at stage %s (%s): %s",
                self._last_stage.value,
                exc.category,
                exc.technical_detail,
            )
            diag = self._collect_diagnostics(
                stage=self._last_stage,
                category=exc.category,
                error_detail=exc.technical_detail,
            )
            self._safe_stop_partial_runtime()
            with self._lock:
                self._running = False
                self._ready = False
            if not self._cancel_event.is_set():
                self.startup_failed.emit(exc.user_message, exc.category, diag)
        except Exception as exc:
            logger.exception("Unexpected startup failure at stage %s.", self._last_stage.value)
            diag = self._collect_diagnostics(
                stage=self._last_stage,
                category="unexpected_error",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            self._safe_stop_partial_runtime()
            with self._lock:
                self._running = False
                self._ready = False
            if not self._cancel_event.is_set():
                self.startup_failed.emit(
                    f"Terjadi kesalahan tak terduga saat menyiapkan CASSANDRA: {exc}",
                    "unexpected_error",
                    diag,
                )
