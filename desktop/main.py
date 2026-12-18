"""Entry point and non-blocking inference controller for CASSANDRA desktop app.

Usage:
    python -m desktop.main
    python -m desktop.main --start-compact
    python -m desktop.main --auto-close-ms 1500
    python -m desktop.main --smoke-prompt "Halo CASSANDRA, aku sedikit lelah hari ini."

The app opens straight into the device owner's conversation. Who is talking is worked out
from the conversation itself, see ``desktop.speaker_sessions``.
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import sys
import threading
import uuid
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, ContextManager, Optional, Sequence

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QMenu,
    QMessageBox,
    QSystemTrayIcon,
    QWidget,
)

from continual_learning.dataset_builder import DatasetBuilder
from continual_learning.experience_store import ExperienceStore, ExperienceStoreError
from continual_learning.feedback_collector import FeedbackCollector
from continual_learning.memory.memory_extractor import (
    ExtractionBatchResult,
    MemoryExtractor,
)
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.user_profiles import (
    ConversationSession,
    ProfileContext,
)
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.backends.llama_cpp_backend import LlamaCppBackend
from core.inference import (
    InferenceCancelledError,
    InferenceEngine,
    InferenceError,
    InferenceOOMError,
    InferenceResult,
)
from core.model_loader import (
    AdapterLoadError,
    CudaUnavailableError,
    ModelLoaderError,
    ModelOOMError,
    SwitchResult,
    get_shared_model_loader,
    measure_memory_snapshot,
    reset_shared_model_loader,
)
from core.model_monitor import ModelMonitor
from core.model_profiles import ModelProfileCatalog
from core.model_registry import ModelRegistry, ModelVersion
from core.startup_manager import StartupManager, StartupResult
from core.tool_orchestrator import ToolDefinition, ToolOrchestrator, ToolPolicy
from core.vision_client import PriorityGpuGate, QwenVisionService
from desktop.speaker_sessions import SpeakerSessionManager
from desktop.ui.chat_panel import LOCAL_REPLY_META_ID, ChatPanel
from desktop.ui.feedback_dialog import CorrectionDialog, ExperienceReviewDialog
from desktop.ui.floating_widget import FloatingWidget, WindowMode
from desktop.ui.knowledge_dialog import KnowledgeRagDialog
from desktop.ui.memory_dialog import MemoryManagementDialog
from desktop.ui.monitoring_dialog import ModelMonitoringDialog
from rag.agentic_orchestrator import AgenticRagOrchestrator
from rag.embedding_client import EmbeddingServerConfig, LlamaCppEmbeddingClient
from rag.exa_provider import ExaConfig, ExaSearchProvider
from rag.exa_security import ExaApiKeyVault
from rag.exa_tools import ExaTurnBudget, build_exa_tool_definitions
from rag.multimodal_ingestor import MultimodalKnowledgeIngestor
from rag.vector_store import RagIndexStore

logger = logging.getLogger("cassandra.desktop")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "app_config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "app_name": "CASSANDRA",
    "tagline": "Your Personal AI Wellness Companion.",
    "non_clinical_notice": (
        "Pendamping refleksi diri & kesejahteraan non-klinis — "
        "bukan layanan diagnosis atau terapi medis."
    ),
    "welcome_message": (
        "Halo, aku CASSANDRA. Kamu bisa menuliskan apa yang sedang kamu "
        "pikirkan atau rasakan. Aku di sini untuk menemanimu berefleksi."
    ),
    "window": {
        "initial_mode": "expanded",
        "compact_size": [64, 64],
        "expanded_size": [390, 560],
        "always_on_top": True,
        "margin_px": 24,
        "opacity": 0.98,
    },
    "model": {
        "model_id": "qwen35-4b-q4-k-m",
        "base_model": "Qwen/Qwen3.5-4B",
        "runtime_backend": "llama.cpp",
        "quantization": "Q4_K_M",
        "model_path": "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf",
        "enable_thinking": False,
        "lazy_load": False,
    },
    "startup": {
        "preload_on_launch": True,
        "warmup_max_tokens": 8,
        "dynamic_greeting_enabled": True,
        "stale_thread_retire_days": 21,
    },
    "llama_cpp": {
        "binary_path": "tools/llama.cpp/llama-server.exe",
        "model_path": "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf",
        "model_alias": "qwen35-4b-q4-k-m",
        "base_model": "Qwen/Qwen3.5-4B",
        "quantization": "Q4_K_M",
        "expected_architecture": "qwen35",
        "expected_sha256": "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14",
        "host": "127.0.0.1",
        "port": 12345,
        "n_gpu_layers": 99,
        "context_length": 4096,
        "parallel_slots": 1,
        "jinja": True,
        "reasoning_mode": "off",
        "reasoning_format": "deepseek",
        "spec_type": "none",
        "cache_ram_mib": 512,
        "flash_attn": "auto",
        "no_webui": True,
        "no_mmproj": False,
        "mmproj_path": "models/gguf/qwen35-4b/mmproj-Qwen3.5-4B-Q8_0.gguf",
        "mmproj_sha256": "5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654",
        "mmproj_offload": True,
        "image_max_tokens": 512,
        "log_verbosity": 4,
        "startup_timeout_s": 90,
        "shutdown_timeout_s": 10,
        "request_timeout_s": 120,
        "tool_calling_enabled": False,
        "max_tool_rounds": 3,
    },
    "model_registry": {
        "default_active_model_id": "qwen35-4b-q4-k-m",
        "fallback_model_id": None,
        "min_free_ram_mb": 512,
        "min_free_vram_mb": 1600,
        "registered_models": [],
    },
    "monitoring": {
        "privacy_mode": True,
        "store_raw_debug_content": False,
        "monitoring_export_dir": "data/monitoring",
    },
    "memory": {
        "auto_memory_enabled": True,
        "rust_backend_mode": "auto",
        "min_confidence": 0.65,
        "top_k_retrieval": 4,
        "max_context_tokens": 220,
        "temp_memory_expiry_days": 7,
        "max_extraction_queue": 4,
        "min_free_ram_for_extraction_mb": 64,
        "memory_export_dir": "data/memory",
    },
    "adaptive_greeting": {
        "enabled": True,
        "cooldown_minutes": 180,
    },
    "hybrid_rag": {
        "external_search_enabled": False,
        "provider": "none",
        "max_results": 3,
        "max_external_context_tokens": 320,
    },
    "inference": {
        "max_prompt_tokens": 2048,
        "max_history_messages": 16,
        "max_new_tokens": 256,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "repetition_penalty": 1.08,
    },
    "conversation": {
        "adaptive_depth_enabled": True,
        "deep_max_new_tokens": 448,
    },
    "paths": {
        "data_dir": "data",
        "journal_dir": "data/journal",
        "feedback_dir": "data/feedback",
        "evaluations_dir": "data/evaluations",
        "monitoring_dir": "data/monitoring",
        "models_dir": "models",
        "gguf_dir": "models/gguf/qwen35-4b",
    },
}


_STOP_WORKER = object()


class _PythonWorkerThread:
    """Managed Python threading.Thread running sequential GPU tasks safely.

    Using a native CPython threading.Thread instead of a C++ QThread::exec()
    event loop keeps a single CPython-owned PyThreadState for the entire
    lifetime of the thread, preventing the Python 3.13 + PySide6 + PyTorch
    ``_PyThreadState_Attach: non-NULL old thread state`` fatal crash on
    multi-turn inference.
    """

    def __init__(
        self,
        worker: "InferenceWorker",
        task_queue: "queue.Queue[Any]",
        name: str = "CassandraInferenceThread",
    ) -> None:
        self._worker = worker
        self._queue = task_queue
        self._thread = threading.Thread(
            target=self._loop,
            name=name,
            daemon=True,
        )

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def isRunning(self) -> bool:
        """Qt-compatible liveness predicate (preserves M2 test interface)."""
        return self._thread.is_alive()

    @property
    def ident(self) -> Optional[int]:
        return self._thread.ident

    def stop(self, timeout_ms: int = 8000) -> bool:
        """Signal loop termination and wait cleanly for current step to finish."""
        if not self._thread.is_alive():
            return True
        self._queue.put(_STOP_WORKER)
        self._thread.join(timeout=max(0.1, timeout_ms / 1000.0))
        return not self._thread.is_alive()

    def _loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is _STOP_WORKER:
                self._queue.task_done()
                break
            try:
                kind = task[0]
                if kind == "generate":
                    if len(task) >= 7:
                        _, user_message, history, session, may_ask, keep_message, image_paths = task
                    else:
                        _, user_message, history, session, may_ask, keep_message = task
                        image_paths = ()
                    self._worker.run_generation(
                        user_message,
                        history,
                        session,
                        may_ask,
                        keep_message,
                        image_paths=image_paths,
                    )
                elif kind == "close_session":
                    self._worker.run_close_session()
                elif kind == "reset_context":
                    self._worker.run_reset_context()
                elif kind == "retract_turn":
                    _, request_id, since, session = task
                    self._worker.run_retract_turn(request_id, since, session)
                elif kind == "learn_people":
                    _, user_message, recent, session = task
                    self._worker.run_learn_people(user_message, recent, session)
                elif kind == "connect_stories":
                    _, session = task
                    self._worker.run_connect_stories(session)
                elif kind == "preload":
                    self._worker.run_preload()
                elif kind == "unload":
                    self._worker.run_unload()
                elif kind == "switch":
                    _, target_version, fallback_version = task
                    self._worker.run_switch_model(target_version, fallback_version)
                elif kind == "extract_memory":
                    _, user_message, assistant_response, request_id, recent, session = task
                    self._worker.run_memory_extraction(
                        user_message=user_message,
                        assistant_response=assistant_response,
                        request_id=request_id,
                        recent_user_messages=recent,
                        session=session,
                    )
            except Exception:
                logger.exception("Unhandled error in background worker loop.")
            finally:
                self._queue.task_done()


class InferenceWorker(QObject):
    """Signal bridge executed from a dedicated Python threading.Thread.

    Never mutates Qt widgets directly; emitting signals connected via
    Qt.QueuedConnection posts thread-safe events to the GUI thread.
    """

    status_updated = Signal(str)
    model_state_changed = Signal(bool, str)
    generation_finished = Signal(object)
    generation_failed = Signal(str)
    preload_finished = Signal(bool, str)
    unload_finished = Signal()
    switch_finished = Signal(object)
    memory_extracted = Signal(object, object)  # ExtractionBatchResult, its ConversationSession
    stories_connected = Signal(int)
    session_closed = Signal()

    def __init__(
        self,
        engine: InferenceEngine,
        cancel_event: threading.Event,
        shutdown_event: threading.Event,
        memory_extractor: Optional[MemoryExtractor] = None,
        min_free_ram_for_extraction_mb: float = 256.0,
        on_extraction_done: Optional[Any] = None,
        profile_context: Optional[ProfileContext] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._cancel_event = cancel_event
        self._shutdown_event = shutdown_event
        self._profile_context = profile_context
        self._memory_extractor = memory_extractor
        self._min_free_ram_for_extraction_mb = max(0.0, float(min_free_ram_for_extraction_mb))
        self._on_extraction_done = on_extraction_done

    def _engine_is_loaded(self) -> bool:
        if hasattr(self._engine, "is_model_loaded"):
            return bool(self._engine.is_model_loaded)
        return bool(self._engine.model_loader.is_loaded)

    def _engine_active_model_id(self) -> str:
        if hasattr(self._engine, "active_model_id"):
            return str(self._engine.active_model_id)
        return str(
            getattr(
                self._engine.model_loader,
                "active_model_id",
                self._engine.model_loader.model_id,
            )
        )

    def _engine_backend_name(self) -> str:
        return str(getattr(self._engine, "active_backend_name", "llama.cpp"))

    def _as_speaker_of(self, session: Optional[ConversationSession]) -> ContextManager[None]:
        """Read and write as the person who sent the message, whoever is talking now."""
        if session is None or self._profile_context is None:
            return nullcontext()
        return self._profile_context.bound(session.profile_id, session.speaker)

    def run_close_session(self) -> None:
        """Clear speaker-specific engine state once every earlier task is finished.

        Tasks run in order and queued signals arrive in order, so when the GUI receives
        ``session_closed`` nothing from the old session can still reach it.
        """
        try:
            self.run_reset_context()
        finally:
            self.session_closed.emit()

    def run_reset_context(self) -> None:
        """Forget what the engine derived from the previous speaker."""
        if hasattr(self._engine, "reset_session_context"):
            self._engine.reset_session_context()

    def run_retract_turn(
        self, request_id: str, since: str, session: ConversationSession
    ) -> None:
        """Take back what one message stored for a person who did not write it."""
        if self._memory_extractor is None:
            return
        with self._as_speaker_of(session):
            undone = self._memory_extractor._manager.retract_turn(request_id, since=since)
        logger.info("Retracted %d records after a speaker correction.", undone)

    def run_learn_people(
        self, user_message: str, recent_user_messages: Sequence[str], session: ConversationSession
    ) -> None:
        """Keep what a message says about people when the app answered it without the model.

        The answer already took in what the owner said about a relationship.
        """
        if self._memory_extractor is None or self._shutdown_event.is_set():
            return
        request_id = f"req-{uuid.uuid4()}"
        with self._as_speaker_of(session):
            told = self._memory_extractor.learn_people(
                user_message,
                source_request_id=request_id,
                recent_user_messages=recent_user_messages,
                relationships_settled=True,
            )
        learned_count = len(told.learned_ids or told.person_ids)
        if learned_count:
            self.memory_extracted.emit(
                ExtractionBatchResult(
                    source_request_id=request_id, status="completed", people_saved=learned_count
                ),
                session,
            )

    def run_connect_stories(self, session: ConversationSession) -> None:
        """Link stories that were saved before the person in them was known."""
        if self._memory_extractor is None or self._shutdown_event.is_set():
            return
        with self._as_speaker_of(session):
            if not self._memory_extractor._manager.is_auto_memory_enabled():
                return
            linked = self._memory_extractor.people.connect_stories()
        if linked:
            logger.info("Linked %d earlier stories to known people.", linked)
            self.stories_connected.emit(linked)

    def run_generation(
        self,
        user_message: str,
        history: list[dict[str, str]],
        session: Optional[ConversationSession] = None,
        may_ask: bool = True,
        keep_message: bool = True,
        image_paths: Sequence[str] = (),
    ) -> None:
        """Execute local inference off the GUI thread."""
        if self._cancel_event.is_set():
            return

        was_loaded = self._engine_is_loaded()
        prev_model_id = self._engine_active_model_id()
        prev_backend = self._engine_backend_name()
        try:
            with self._as_speaker_of(session):
                result = self._engine.generate_reply(
                    user_message=user_message,
                    history=history,
                    status_callback=self._emit_status,
                    cancel_event=self._cancel_event,
                    **({} if may_ask else {"may_ask": False}),
                    **({} if keep_message else {"keep_message": False}),
                    **({"image_paths": tuple(image_paths)} if image_paths else {}),
                )
            if self._cancel_event.is_set():
                self._take_back_unanswered(session)
                return

            now_loaded = self._engine_is_loaded()
            now_model_id = self._engine_active_model_id()
            now_backend = self._engine_backend_name()
            if now_loaded and (
                not was_loaded
                or now_model_id != prev_model_id
                or now_backend != prev_backend
            ):
                backend_label = (
                    "llama.cpp" if now_backend == "llama.cpp" else "CUDA"
                )
                self.model_state_changed.emit(
                    True,
                    f"Siap · {now_model_id} aktif ({backend_label})",
                )
            self.generation_finished.emit(result)

        except InferenceCancelledError:
            logger.info("Background inference cancelled cleanly.")
            self._take_back_unanswered(session)
        except (
            CudaUnavailableError,
            ModelOOMError,
            AdapterLoadError,
            InferenceOOMError,
        ) as exc:
            self._take_back_unanswered(session)
            self.generation_failed.emit(str(exc))
        except (ModelLoaderError, InferenceError, ValueError) as exc:
            self._take_back_unanswered(session)
            self.generation_failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Unexpected error during background inference.")
            self._take_back_unanswered(session)
            self.generation_failed.emit(
                f"Terjadi kesalahan tak terduga saat inferensi lokal: {exc}"
            )

    def _take_back_unanswered(self, session: Optional[ConversationSession]) -> None:
        """Forget what a message told when the chat drops it. Closing the app does not drop it."""
        if self._shutdown_event.is_set() or not hasattr(self._engine, "take_back_unanswered"):
            return
        try:
            with self._as_speaker_of(session):
                self._engine.take_back_unanswered()
        except Exception as exc:
            logger.warning("Unanswered message not taken back: %s", type(exc).__name__)

    def run_preload(self) -> None:
        """Explicitly pre-load the active local model off the GUI thread."""
        if self._cancel_event.is_set():
            return
        try:
            active_id = self._engine_active_model_id()
            backend = self._engine_backend_name()
            self._emit_status(f"Memuat model lokal {active_id} ({backend})...")
            if hasattr(self._engine, "load_active_model"):
                self._engine.load_active_model()
            else:
                self._engine.model_loader.load()
            if self._cancel_event.is_set():
                return
            backend_label = "llama.cpp" if backend == "llama.cpp" else "CUDA"
            detail = f"Siap · {active_id} aktif ({backend_label})"
            self.model_state_changed.emit(True, detail)
            self.preload_finished.emit(True, detail)
        except Exception as exc:
            self.preload_finished.emit(False, str(exc))

    def run_unload(self) -> None:
        """Explicitly unload the active local model / stop llama-server and free VRAM."""
        try:
            if hasattr(self._engine, "unload_active_model"):
                self._engine.unload_active_model()
            else:
                self._engine.model_loader.unload()
        finally:
            self.model_state_changed.emit(False, "Siap · Model dilepas (lazy)")
            self.unload_finished.emit()

    def run_switch_model(
        self,
        target_version: object,
        fallback_version: object,
    ) -> None:
        """Safely unload previous model and load target model off the GUI thread."""
        if self._cancel_event.is_set():
            return
        if not isinstance(target_version, ModelVersion):
            return
        fb = fallback_version if isinstance(fallback_version, ModelVersion) else None
        self._emit_status(
            f"Melepas model lama & memuat {target_version.model_id} ({target_version.runtime_backend})..."
        )
        if hasattr(self._engine, "switch_model"):
            result = self._engine.switch_model(
                target_version=target_version,
                fallback_version=fb,
                load_now=True,
                status_callback=self._emit_status,
            )
        else:
            result = self._engine.model_loader.switch_model(
                target_model_id=target_version.model_id,
                target_base_model=target_version.base_model,
                target_adapter_path=target_version.adapter_path,
                target_adapter_sha256=target_version.adapter_sha256,
                fallback_model_id=fb.model_id if fb else None,
                fallback_base_model=fb.base_model if fb else None,
                fallback_adapter_path=fb.adapter_path if fb else None,
                fallback_adapter_sha256=fb.adapter_sha256 if fb else None,
                load_now=True,
            )
        backend_label = (
            "llama.cpp" if self._engine_backend_name() == "llama.cpp" else "CUDA"
        )
        rt_status = (
            self._engine.runtime_status_summary()
            if hasattr(self._engine, "runtime_status_summary")
            else {}
        )
        badge = str(rt_status.get("status_badge") or "").strip()
        if result.loaded_now:
            self.model_state_changed.emit(
                True, badge or f"Siap · {result.active_model_id} aktif ({backend_label})"
            )
        else:
            self.model_state_changed.emit(
                False, badge or f"Siap · {result.active_model_id} (belum dimuat)"
            )
        self.switch_finished.emit(result)

    def run_memory_extraction(
        self,
        *,
        user_message: str,
        assistant_response: str,
        request_id: str,
        recent_user_messages: Sequence[str] = (),
        session: Optional[ConversationSession] = None,
    ) -> None:
        with self._as_speaker_of(session):
            self._extract_memory(
                user_message=user_message,
                assistant_response=assistant_response,
                request_id=request_id,
                recent_user_messages=recent_user_messages,
                session=session,
            )

    def _extract_memory(
        self,
        *,
        user_message: str,
        assistant_response: str,
        request_id: str,
        recent_user_messages: Sequence[str],
        session: Optional[ConversationSession],
    ) -> None:
        """Process low-priority local memory extraction safely after chat inference.

        Never raises errors into the chat UI and gracefully defers passive
        extraction when system RAM is below headroom (explicit story saves
        bypass the RAM defer check since they are lightweight SQLite writes).
        """
        try:
            if self._shutdown_event.is_set() or self._memory_extractor is None:
                return
            from continual_learning.memory.memory_extractor import (
                detect_explicit_story_save_intent,
            )

            is_explicit_save = detect_explicit_story_save_intent(user_message)
            if self._min_free_ram_for_extraction_mb > 0.0 and not is_explicit_save:
                snap = measure_memory_snapshot(allow_import=False)
                if (
                    snap.ram_available_mb is not None
                    and snap.ram_available_mb < self._min_free_ram_for_extraction_mb
                ):
                    logger.info(
                        "Skipping low-priority memory extraction (free RAM %.1f MiB < %.1f MiB).",
                        snap.ram_available_mb,
                        self._min_free_ram_for_extraction_mb,
                    )
                    try:
                        self._memory_extractor._manager.log_extraction_event(
                            source_request_id=request_id or None,
                            extraction_method="rule_structured",
                            status="skipped_low_resource",
                        )
                    except Exception:
                        pass
                    if not self._shutdown_event.is_set():
                        self.memory_extracted.emit(
                            ExtractionBatchResult(
                                source_request_id=request_id or None,
                                status="skipped_low_resource",
                            ),
                            session,
                        )
                    return
            batch = self._memory_extractor.process_turn(
                user_message=user_message,
                assistant_response=assistant_response,
                source_request_id=request_id or None,
                recent_user_messages=recent_user_messages,
            )
            if not self._shutdown_event.is_set():
                self.memory_extracted.emit(batch, session)
        except Exception as exc:
            logger.warning(
                "Background memory extraction isolated safely (%s): %s",
                type(exc).__name__,
                exc,
            )
        finally:
            if callable(self._on_extraction_done):
                self._on_extraction_done()

    def _emit_status(self, message: str) -> None:
        if not self._cancel_event.is_set():
            self.status_updated.emit(message)


class ChatSessionController(QObject):
    """Bridges ChatPanel (GUI thread) and InferenceWorker (Python worker thread)."""

    turn_completed = Signal(object)
    turn_failed = Signal(str)
    model_switched = Signal(object)
    model_unloaded = Signal()
    switch_status_updated = Signal(str)
    memory_updated = Signal(object)
    session_closed = Signal()

    def __init__(
        self,
        chat_panel: ChatPanel,
        engine: InferenceEngine,
        registry: Optional[ModelRegistry] = None,
        config: Optional[dict[str, Any]] = None,
        memory_extractor: Optional[MemoryExtractor] = None,
        profile_context: Optional[ProfileContext] = None,
        profile_catalog: Optional[ModelProfileCatalog] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._chat_panel = chat_panel
        self._engine = engine
        self._registry = registry
        self._profile_catalog = profile_catalog or getattr(engine, "profile_catalog", None)
        self._config = config or {}
        self._memory_extractor = memory_extractor
        self._cancel_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._shutting_down = False
        self._busy = False
        self._generating = False
        self._closing_session = False
        self._session: Optional[ConversationSession] = None
        self.next_reply_may_ask = True  # False when the app asks something right after it
        self.keeps_next_turn = True  # False after "jangan bilang Aris": nothing is learned from it
        self._pending_switch_target: Optional[str] = None
        self._last_submitted_user_message: str = ""
        self._task_queue: queue.Queue[Any] = queue.Queue()

        mem_cfg = self._config.get("memory", {})
        self._max_extraction_queue = max(1, int(mem_cfg.get("max_extraction_queue", 4)))
        self._extraction_lock = threading.Lock()
        self._pending_extractions: int = 0
        self._dropped_extractions: int = 0

        self._worker = InferenceWorker(
            engine=self._engine,
            cancel_event=self._cancel_event,
            shutdown_event=self._shutdown_event,
            memory_extractor=self._memory_extractor,
            profile_context=profile_context,
            min_free_ram_for_extraction_mb=float(
                mem_cfg.get("min_free_ram_for_extraction_mb", 64.0)
            ),
            on_extraction_done=self._mark_extraction_finished,
            parent=self,
        )
        self._thread = _PythonWorkerThread(
            worker=self._worker,
            task_queue=self._task_queue,
            name="CassandraInferenceThread",
        )

        # Queued connections: Python worker thread -> Qt GUI thread
        self._worker.status_updated.connect(
            self._on_status_updated, Qt.ConnectionType.QueuedConnection
        )
        self._worker.model_state_changed.connect(
            self._on_model_state_changed, Qt.ConnectionType.QueuedConnection
        )
        self._worker.generation_finished.connect(
            self._on_generation_finished, Qt.ConnectionType.QueuedConnection
        )
        self._worker.generation_failed.connect(
            self._on_generation_failed, Qt.ConnectionType.QueuedConnection
        )
        self._worker.preload_finished.connect(
            self._on_preload_finished, Qt.ConnectionType.QueuedConnection
        )
        self._worker.unload_finished.connect(
            self._on_unload_finished, Qt.ConnectionType.QueuedConnection
        )
        self._worker.switch_finished.connect(
            self._on_switch_finished, Qt.ConnectionType.QueuedConnection
        )
        self._worker.memory_extracted.connect(
            self._on_memory_extracted, Qt.ConnectionType.QueuedConnection
        )
        self._worker.stories_connected.connect(
            self._on_stories_connected, Qt.ConnectionType.QueuedConnection
        )
        self._worker.session_closed.connect(
            self._on_session_closed, Qt.ConnectionType.QueuedConnection
        )

        # Bind UI submissions
        self._chat_panel.message_submitted.connect(self._on_message_submitted)
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def worker_thread(self) -> _PythonWorkerThread:
        return self._thread

    def begin_session(self, session: ConversationSession) -> None:
        """Attribute every following message to ``session``."""
        self._session = session

    def request_context_reset(self) -> None:
        """Clear the engine's working context before the next speaker's first message."""
        if not self._shutting_down:
            self._task_queue.put(("reset_context",))

    def retract_turn(self, request_id: str, *, since: str, session: ConversationSession) -> None:
        """Take back what a message stored, on the worker and after pending extractions."""
        if not self._shutting_down:
            self._task_queue.put(("retract_turn", request_id, since, session))

    def learn_people(self, user_message: str) -> None:
        """Keep what a message says about people that the app answers without the model."""
        if self._shutting_down or self._memory_extractor is None or self._session is None:
            return
        recent = [m["content"] for m in self._chat_panel.get_history() if m["role"] == "user"]
        self._task_queue.put(("learn_people", user_message, tuple(recent[-4:]), self._session))

    def connect_stories(self) -> None:
        """Link earlier stories to the people in them, after the app was opened."""
        if not self._shutting_down and self._memory_extractor is not None and self._session is not None:
            self._task_queue.put(("connect_stories", self._session))

    def extract_earlier_turns(self, history: Sequence[dict[str, str]]) -> None:
        """Learn from turns that were not stored for this speaker when they were said."""
        if self._shutting_down or self._memory_extractor is None or self._session is None:
            return
        said: list[str] = []
        for message, reply in zip(history, history[1:]):
            if message.get("role") != "user" or reply.get("role") != "assistant":
                continue
            with self._extraction_lock:
                self._pending_extractions += 1
            self._task_queue.put(
                (
                    "extract_memory",
                    message["content"],
                    reply["content"],
                    f"req-{uuid.uuid4()}",
                    tuple(said[-4:]),
                    self._session,
                )
            )
            said.append(message["content"])

    def close_session(self) -> None:
        """Stop the running reply and report ``session_closed`` once nothing is pending.

        Memories of replies that already finished are still saved for their own speaker.
        """
        if self._shutting_down or self._closing_session:
            return
        self._closing_session = True
        if self._generating:
            self._cancel_event.set()
        self._chat_panel.set_loading(True, "Menyiapkan obrolan...")
        self._task_queue.put(("close_session",))

    @Slot()
    def _on_session_closed(self) -> None:
        self._session = None
        self._busy = self._generating = self._closing_session = False
        self._cancel_event.clear()
        self._last_submitted_user_message = ""
        self._last_submitted_user_history = []
        if self._shutting_down:
            return
        self._chat_panel.rollback_last_unanswered_user_turn()
        self._chat_panel.set_loading(False)
        self.session_closed.emit()

    @property
    def pending_extraction_count(self) -> int:
        with self._extraction_lock:
            return self._pending_extractions

    @property
    def dropped_extraction_count(self) -> int:
        with self._extraction_lock:
            return self._dropped_extractions

    def _mark_extraction_finished(self) -> None:
        with self._extraction_lock:
            self._pending_extractions = max(0, self._pending_extractions - 1)

    def enqueue_memory_extraction(
        self,
        *,
        user_message: str,
        assistant_response: str,
        request_id: str,
        recent_user_messages: Sequence[str] = (),
    ) -> bool:
        """Queue a bounded low-priority memory extraction job on the same sequential worker."""
        if self._shutting_down or self._memory_extractor is None:
            return False
        with self._extraction_lock:
            if self._pending_extractions >= self._max_extraction_queue:
                self._dropped_extractions += 1
                logger.info(
                    "Extraction queue full (%d/%d); gracefully dropping low-priority extraction.",
                    self._pending_extractions,
                    self._max_extraction_queue,
                )
                try:
                    self._memory_extractor._manager.log_extraction_event(
                        source_request_id=request_id or None,
                        extraction_method="rule_structured",
                        status="skipped_queue_full",
                    )
                except Exception:
                    pass
                return False
            self._pending_extractions += 1
        self._task_queue.put(
            (
                "extract_memory",
                user_message,
                assistant_response,
                request_id,
                tuple(recent_user_messages),
                self._session,
            )
        )
        return True

    @Slot(str, list)
    def _on_message_submitted(
        self, user_message: str, history: list[dict[str, str]]
    ) -> None:
        if self._shutting_down or self._busy or self._closing_session:
            return
        self._busy = self._generating = True
        self._last_submitted_user_message = user_message
        self._last_submitted_user_history = [
            str(m.get("content", ""))
            for m in (history or [])
            if isinstance(m, dict) and m.get("role") == "user"
        ][-4:]
        self._cancel_event.clear()
        history_copy = [dict(item) for item in history]
        pending_imgs = (
            tuple(self._chat_panel.consume_pending_images())
            if hasattr(self._chat_panel, "consume_pending_images")
            else ()
        )
        self._task_queue.put(
            (
                "generate",
                user_message,
                history_copy,
                self._session,
                self.next_reply_may_ask,
                self.keeps_next_turn,
                pending_imgs,
            )
        )

    def request_preload(self) -> None:
        """Trigger explicit background model loading."""
        if self._shutting_down or self._busy:
            return
        self._busy = True
        self._cancel_event.clear()
        self._chat_panel.set_error(None)
        active_id = getattr(
            self._engine,
            "active_model_id",
            getattr(self._engine.model_loader, "active_model_id", self._engine.model_loader.model_id),
        )
        self._chat_panel.set_loading(
            True,
            f"Memuat model lokal {active_id}...",
        )
        self._task_queue.put(("preload",))

    def request_unload(self) -> None:
        """Trigger explicit background model unloading to free VRAM."""
        if self._shutting_down or self._busy:
            return
        self._busy = True
        self._chat_panel.set_loading(True, "Melepas model & membebaskan VRAM...")
        self._task_queue.put(("unload",))

    def request_switch_model(self, target_model_id: str) -> None:
        """Safely switch active model/profile on the background worker thread with fallback."""
        if self._shutting_down or self._busy:
            return
        target: Optional[ModelVersion] = None
        if self._profile_catalog is not None:
            prof = self._profile_catalog.get_profile(target_model_id)
            if prof is not None:
                target = prof.to_model_version(active_status=False)
        if target is None and self._registry is not None:
            target = self._registry.get_model(target_model_id)
        if target is None:
            self._chat_panel.set_error(
                f"Model '{target_model_id}' tidak ditemukan di registry/profil."
            )
            return
        fallback = (
            self._profile_catalog.fallback_profile.to_model_version(active_status=True)
            if self._profile_catalog is not None
            else (self._registry.get_fallback_model(self._config) if self._registry is not None else None)
        )
        self._busy = True
        self._pending_switch_target = target.model_id
        self._cancel_event.clear()
        self._chat_panel.set_error(None)
        self._chat_panel.set_loading(
            True, f"Mengganti model ke {target.display_name}..."
        )
        self._task_queue.put(("switch", target, fallback))

    def sync_chat_panel_runtime_badge(
        self, *, notice_override: Optional[str] = None
    ) -> None:
        """Push active profile badge, vision state, and runtime warnings to ChatPanel."""
        if not hasattr(self._chat_panel, "set_runtime_profile_state"):
            return
        prof = getattr(self._engine, "active_profile", None)
        rt = (
            self._engine.runtime_status_summary()
            if hasattr(self._engine, "runtime_status_summary")
            else {}
        )
        if prof is not None:
            loaded = bool(rt.get("is_loaded", False))
            vis_active = bool(rt.get("vision_enabled", False)) if loaded else prof.supports_vision
            badge = prof.format_status_badge(online=loaded, vision_active=vis_active)
            mem_warn = notice_override or rt.get("runtime_memory_warning")
            self._chat_panel.set_runtime_profile_state(
                display_name=prof.display_name,
                status_badge=badge,
                loaded=loaded,
                tier=prof.tier,
                modality=prof.modality,
                vision_available=vis_active,
                experimental_warning=prof.experimental_warning if prof.is_experimental else "",
                runtime_memory_warning=mem_warn,
            )

    @Slot(str)
    def _on_status_updated(self, message: str) -> None:
        if self._shutting_down:
            return
        if self._chat_panel.is_loading:
            self._chat_panel.set_status(message, level="loading")
        if self._pending_switch_target is not None:
            self.switch_status_updated.emit(message)

    @Slot(bool, str)
    def _on_model_state_changed(self, is_loaded: bool, detail: str) -> None:
        if self._shutting_down:
            return
        if getattr(self._engine, "active_profile", None) is not None:
            self.sync_chat_panel_runtime_badge()
        else:
            self._chat_panel.set_model_loaded(is_loaded, detail=detail)

    @Slot(object)
    def _on_generation_finished(self, result: object) -> None:
        self._generating = False
        if self._shutting_down or self._closing_session:
            self._busy = False
            return

        if isinstance(result, InferenceResult):
            pre_batch = getattr(result, "precommitted_memory_batch", None)
            # Enqueue post-turn local memory extraction BEFORE releasing _busy or
            # re-enabling chat input so the single FIFO worker thread ALWAYS executes
            # and commits Turn N extraction before Turn N+1 generation/recall starts.
            # Skip redundant post-turn extraction when sync pre-commit already processed this turn.
            if (
                pre_batch is None
                and self._memory_extractor is not None
                and result.used_model
                and self.keeps_next_turn
                and self._last_submitted_user_message
            ):
                self.enqueue_memory_extraction(
                    user_message=self._last_submitted_user_message,
                    assistant_response=result.response_text,
                    request_id=result.request_id,
                    recent_user_messages=getattr(self, "_last_submitted_user_history", ()),
                )

            self._busy = False
            res_source = getattr(result, "resolution_source", "model")
            if isinstance(pre_batch, ExtractionBatchResult):
                failed_total = pre_batch.total_failed_or_rejected
                if pre_batch.total_persisted > 0 or failed_total > 0:
                    self._chat_panel.show_memory_saved_notice(
                        pre_batch.total_persisted,
                        pre_batch.persisted_categories,
                        failed_count=failed_total,
                    )
                self.memory_updated.emit(pre_batch)
            elif res_source in ("interaction_rule_saved", "interaction_rule_deleted", "interaction_rule"):
                # Immediately notify any open MemoryManagementDialog to refresh Tab 7!
                self.memory_updated.emit(
                    {"source": res_source, "request_id": result.request_id}
                )
            elif getattr(result, "people_learned", 0):
                self.memory_updated.emit(
                    {"source": "people_learned", "request_id": result.request_id}
                )
            if res_source == "personal_memory":
                meta = f"Memori pribadi lokal · {result.model_id}"
            elif res_source.startswith("interaction_rule"):
                meta = f"Aturan interaksi lokal · {result.model_id}"
            elif res_source == "speaker_privacy":
                meta = LOCAL_REPLY_META_ID
            elif result.used_model:
                backend_tag = (
                    f" ({result.runtime_backend})"
                    if getattr(result, "runtime_backend", "transformers") == "llama.cpp"
                    else ""
                )
                meta = (
                    f"{result.model_id}{backend_tag} · {result.latency_ms / 1000.0:.2f} dtk · "
                    f"{result.generated_tokens} token"
                )
                cits = getattr(result, "rag_citations", ()) or ()
                if cits:
                    cit_labels: list[str] = []
                    for c in cits[:2]:
                        if c.get("domain") == "external_web":
                            cit_labels.append(f"Web Exa: {c.get('title', 'web')}")
                        else:
                            lbl = str(c.get("source_path") or c.get("title") or "dokumen")
                            if c.get("page_number"):
                                lbl += f" (Hal. {c['page_number']})"
                            if c.get("timestamp_label"):
                                lbl += f" [{c['timestamp_label']}]"
                            cit_labels.append(lbl)
                    if getattr(result, "rag_used_visual_reinspection", False):
                        meta += " · Vision"
                    meta += " · Sumber: " + "; ".join(cit_labels)
            else:
                meta = f"Dukungan keamanan lokal · {result.model_id}"
            self._chat_panel.add_assistant_message(
                result.response_text,
                meta_text=meta,
                request_id=result.request_id,
                model_id=result.model_id,
            )
            self._chat_panel.set_loading(False)
            if getattr(self._engine, "active_profile", None) is not None:
                self.sync_chat_panel_runtime_badge()
            self.turn_completed.emit(result)
        else:
            self._busy = False
            self._chat_panel.set_loading(False)

    @Slot(object, object)
    def _on_memory_extracted(
        self, batch: object, session: Optional[ConversationSession] = None
    ) -> None:
        if self._shutting_down:
            return
        if isinstance(batch, ExtractionBatchResult):
            # What was kept for one person is not announced to the next one
            same_person = session is None or self._session is None or (
                session.profile_id == self._session.profile_id
            )
            failed_total = batch.total_failed_or_rejected
            if (batch.total_persisted > 0 or failed_total > 0) and same_person:
                self._chat_panel.show_memory_saved_notice(
                    batch.total_persisted,
                    batch.persisted_categories,
                    failed_count=failed_total,
                )
            self.memory_updated.emit(batch)

    @Slot(int)
    def _on_stories_connected(self, linked: int) -> None:
        if not self._shutting_down:
            self.memory_updated.emit({"source": "stories_connected", "linked": linked})

    @Slot(str)
    def _on_generation_failed(self, error_text: str) -> None:
        self._busy = self._generating = False
        if self._shutting_down or self._closing_session:
            return
        self._chat_panel.rollback_last_unanswered_user_turn()
        self._chat_panel.set_loading(False)
        self._chat_panel.set_error(error_text)
        self.turn_failed.emit(error_text)

    @Slot(bool, str)
    def _on_preload_finished(self, ok: bool, detail: str) -> None:
        self._busy = False
        if self._shutting_down:
            return
        self._chat_panel.set_loading(False)
        if not ok:
            self._chat_panel.set_error(detail)

    @Slot()
    def _on_unload_finished(self) -> None:
        self._busy = False
        if self._shutting_down:
            return
        self._chat_panel.set_loading(False)
        self.sync_chat_panel_runtime_badge()
        self.model_unloaded.emit()

    @Slot(object)
    def _on_switch_finished(self, result: object) -> None:
        self._busy = False
        target_id = self._pending_switch_target
        self._pending_switch_target = None
        if self._shutting_down:
            return

        self._chat_panel.set_loading(False)
        if isinstance(result, SwitchResult):
            if self._registry is not None:
                try:
                    # Only update canonical SQLite active_status for registered production models;
                    # experimental Gemma profiles stay session-level unless owner opts in separately.
                    if self._registry.get_model(result.active_model_id) is not None:
                        self._registry.set_active_model(result.active_model_id)
                    status = (
                        "switched"
                        if result.success
                        else ("fallback" if result.fell_back else "failed")
                    )
                    reason = result.error or result.message
                    self._registry.record_switch_event(
                        from_model_id=result.previous_model_id,
                        to_model_id=target_id or result.active_model_id,
                        status=status,
                        reason=reason,
                    )
                except Exception as exc:
                    logger.warning("Failed to audit model switch event: %s", exc)

            if self._profile_catalog is not None:
                rem_flag, _ = self._profile_catalog.read_remembered_selection()
                if rem_flag and result.success:
                    self._profile_catalog.save_remembered_selection(
                        remember=True, model_id=result.active_model_id
                    )
                self.sync_chat_panel_runtime_badge()

            if not result.success:
                self._chat_panel.set_error(
                    f"{result.message} ({result.error})"
                    if result.error
                    else result.message
                )
            self.model_switched.emit(result)

    def shutdown(self, timeout_ms: int = 8000, unload_model: bool = True) -> None:
        """Safely cancel pending work, stop the worker thread, and release VRAM."""
        if self._shutting_down:
            return
        self._shutting_down = True
        self._shutdown_event.set()
        self._cancel_event.set()

        if self._thread.isRunning():
            finished = self._thread.stop(timeout_ms=timeout_ms)
            if not finished:
                logger.warning(
                    "Inference thread did not stop within %d ms; continuing shutdown.",
                    timeout_ms,
                )

        if unload_model:
            try:
                if hasattr(self._engine, "unload_active_model"):
                    self._engine.unload_active_model()
                else:
                    self._engine.model_loader.unload()
            except Exception as exc:
                logger.warning("Error unloading active model/server on shutdown: %s", exc)


class FeedbackUIController(QObject):
    """Connects explicit ChatPanel feedback actions to SQLite & local JSONL export."""

    def __init__(
        self,
        chat_panel: ChatPanel,
        collector: FeedbackCollector,
        builder: DatasetBuilder,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._chat_panel = chat_panel
        self._collector = collector
        self._builder = builder

        self._chat_panel.helpful_feedback_requested.connect(self.on_helpful)
        self._chat_panel.not_helpful_feedback_requested.connect(self.on_not_helpful)
        self._chat_panel.correction_feedback_requested.connect(self.on_correction)
        self._chat_panel.save_learning_example_requested.connect(
            self.on_save_learning_example
        )
        self._chat_panel.review_feedback_requested.connect(self.open_review_dialog)

    @Slot(str, str, str)
    def on_helpful(
        self, turn_id: str, user_message: str, assistant_response: str
    ) -> None:
        meta = self._chat_panel.get_turn_metadata(turn_id)
        try:
            self._collector.record_helpful(
                user_message,
                assistant_response,
                request_id=meta.get("request_id"),
                model_id=meta.get("model_id"),
            )
            self._chat_panel.set_turn_feedback_badge(
                turn_id, "Tersimpan lokal: Membantu (belum disetujui untuk latihan)"
            )
        except ExperienceStoreError as exc:
            self._chat_panel.set_error(str(exc))

    @Slot(str, str, str)
    def on_not_helpful(
        self, turn_id: str, user_message: str, assistant_response: str
    ) -> None:
        meta = self._chat_panel.get_turn_metadata(turn_id)
        try:
            self._collector.record_not_helpful(
                user_message,
                assistant_response,
                request_id=meta.get("request_id"),
                model_id=meta.get("model_id"),
            )
            self._chat_panel.set_turn_feedback_badge(
                turn_id,
                "Tersimpan lokal: Kurang membantu (tidak otomatis menjadi target SFT)",
            )
        except ExperienceStoreError as exc:
            self._chat_panel.set_error(str(exc))

    @Slot(str, str, str)
    def on_correction(
        self, turn_id: str, user_message: str, assistant_response: str
    ) -> None:
        dialog = CorrectionDialog(
            user_message=user_message,
            assistant_response=assistant_response,
            mode="correction",
            parent=self._chat_panel,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        meta = self._chat_panel.get_turn_metadata(turn_id)
        try:
            approved = dialog.explicit_consent_and_approved
            self._collector.record_correction(
                user_message=user_message,
                assistant_response=assistant_response,
                preferred_response=dialog.preferred_response,
                preference_category=dialog.preference_category,
                explicit_training_consent=approved,
                approve_for_training=approved,
                request_id=meta.get("request_id"),
                model_id=meta.get("model_id"),
            )
            badge = (
                "Koreksi tersimpan & disetujui untuk tinjauan ekspor"
                if approved
                else "Koreksi tersimpan lokal (belum disetujui untuk latihan)"
            )
            self._chat_panel.set_turn_feedback_badge(turn_id, badge)
        except ExperienceStoreError as exc:
            self._chat_panel.set_error(str(exc))

    @Slot(str, str, str)
    def on_save_learning_example(
        self, turn_id: str, user_message: str, assistant_response: str
    ) -> None:
        dialog = CorrectionDialog(
            user_message=user_message,
            assistant_response=assistant_response,
            mode="learning_example",
            parent=self._chat_panel,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        meta = self._chat_panel.get_turn_metadata(turn_id)
        try:
            approved = dialog.explicit_consent_and_approved
            self._collector.save_learning_example(
                user_message=user_message,
                assistant_response=assistant_response,
                preferred_response=dialog.preferred_response,
                preference_category=dialog.preference_category,
                explicit_training_consent=approved,
                approve_for_training=approved,
                request_id=meta.get("request_id"),
                model_id=meta.get("model_id"),
            )
            badge = (
                "Disimpan sebagai contoh belajar (siap ditinjau sebelum ekspor)"
                if approved
                else "Disimpan lokal sebagai draf contoh belajar"
            )
            self._chat_panel.set_turn_feedback_badge(turn_id, badge)
        except ExperienceStoreError as exc:
            self._chat_panel.set_error(str(exc))

    @Slot()
    def open_review_dialog(self) -> None:
        dialog = ExperienceReviewDialog(
            collector=self._collector,
            builder=self._builder,
            parent=self._chat_panel,
        )
        dialog.exec()


def configure_logging(verbose: bool = False) -> None:
    """Configure concise structured application logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_app_config(config_path: Optional[Path] = None) -> dict[str, Any]:
    """Load application configuration from JSON with safe nested fallback defaults."""
    path = config_path or DEFAULT_CONFIG_PATH
    merged: dict[str, Any] = {
        **DEFAULT_CONFIG,
        "window": dict(DEFAULT_CONFIG["window"]),
        "model": dict(DEFAULT_CONFIG["model"]),
        "llama_cpp": dict(DEFAULT_CONFIG["llama_cpp"]),
        "model_registry": dict(DEFAULT_CONFIG["model_registry"]),
        "monitoring": dict(DEFAULT_CONFIG["monitoring"]),
        "memory": dict(DEFAULT_CONFIG["memory"]),
        "adaptive_greeting": dict(DEFAULT_CONFIG["adaptive_greeting"]),
        "hybrid_rag": dict(DEFAULT_CONFIG["hybrid_rag"]),
        "inference": dict(DEFAULT_CONFIG["inference"]),
        "conversation": dict(DEFAULT_CONFIG["conversation"]),
        "paths": dict(DEFAULT_CONFIG["paths"]),
    }
    if not path.exists():
        logger.warning("Config file not found at %s; using defaults.", path)
        return merged

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            nested_keys = (
                "window",
                "model",
                "llama_cpp",
                "model_registry",
                "monitoring",
                "memory",
                "adaptive_greeting",
                "hybrid_rag",
                "inference",
                "conversation",
                "paths",
            )
            merged.update({k: v for k, v in raw.items() if k not in nested_keys})
            for key in nested_keys:
                override = raw.get(key)
                if isinstance(override, dict):
                    merged[key].update(override)
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Failed to read config %s (%s); using defaults.", path, exc)

    return merged


def create_app_icon(size: int = 64) -> QIcon:
    """Generate CASSANDRA's dark-mode emblem icon programmatically."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    rect = pixmap.rect().adjusted(4, 4, -4, -4)
    gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
    gradient.setColorAt(0.0, QColor("#1D4ED8"))
    gradient.setColorAt(1.0, QColor("#0F172A"))

    painter.setBrush(QBrush(gradient))
    painter.setPen(QPen(QColor("#38BDF8"), 2.5))
    painter.drawEllipse(rect)

    font = painter.font()
    font.setPointSize(int(size * 0.42))
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor("#F0F9FF"))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "C")

    painter.end()
    return QIcon(pixmap)


def create_tray_icon(
    app: QApplication,
    widget: FloatingWidget,
    icon: QIcon,
    controller: Optional[ChatSessionController] = None,
    feedback_controller: Optional[FeedbackUIController] = None,
    open_monitoring_cb: Optional[Any] = None,
    open_memory_cb: Optional[Any] = None,
    open_knowledge_cb: Optional[Any] = None,
    sessions: Optional[SpeakerSessionManager] = None,
) -> Optional[QSystemTrayIcon]:
    """Create and wire Windows system tray controls if tray is available."""
    if not QSystemTrayIcon.isSystemTrayAvailable():
        logger.info("System tray is not available in this session; skipping tray icon.")
        return None

    tray = QSystemTrayIcon(icon, app)
    tray.setToolTip("CASSANDRA — Your Personal AI Wellness Companion")

    menu = QMenu()
    show_action = QAction("Show CASSANDRA", menu)
    show_action.triggered.connect(widget.restore_and_focus)
    menu.addAction(show_action)

    toggle_mode_action = QAction("Toggle Compact / Expanded", menu)
    toggle_mode_action.triggered.connect(widget.toggle_mode)
    menu.addAction(toggle_mode_action)

    pin_action = QAction("Always on Top", menu)
    pin_action.setCheckable(True)
    pin_action.setChecked(widget.is_always_on_top)
    pin_action.triggered.connect(widget.set_always_on_top)
    widget.always_on_top_changed.connect(pin_action.setChecked)
    menu.addAction(pin_action)

    owner_actions: list[QAction] = []
    if controller is not None:
        menu.addSeparator()
        preload_action = QAction("Muat Model Lokal Aktif", menu)
        preload_action.triggered.connect(controller.request_preload)
        menu.addAction(preload_action)

        unload_action = QAction("Lepas Model (Bebaskan VRAM)", menu)
        unload_action.triggered.connect(controller.request_unload)
        menu.addAction(unload_action)
        owner_actions += [preload_action, unload_action]

    personal_actions: list[QAction] = []
    if feedback_controller is not None:
        menu.addSeparator()
        review_action = QAction("Tinjau & Ekspor Feedback", menu)
        review_action.triggered.connect(feedback_controller.open_review_dialog)
        menu.addAction(review_action)
        personal_actions.append(review_action)

    if open_memory_cb is not None:
        memory_action = QAction("Memori Pribadi Lokal", menu)
        memory_action.triggered.connect(open_memory_cb)
        menu.addAction(memory_action)
        personal_actions.append(memory_action)

    if open_knowledge_cb is not None:
        knowledge_action = QAction("Pengetahuan & Hybrid RAG", menu)
        knowledge_action.triggered.connect(open_knowledge_cb)
        menu.addAction(knowledge_action)
        owner_actions.append(knowledge_action)

    if open_monitoring_cb is not None:
        monitoring_action = QAction("Model Monitoring", menu)
        monitoring_action.triggered.connect(open_monitoring_cb)
        menu.addAction(monitoring_action)
        owner_actions.append(monitoring_action)

    if sessions is not None:
        def _apply_permissions() -> None:
            for action in personal_actions:
                action.setEnabled(sessions.can_open_personal_data)
            for action in owner_actions:
                action.setEnabled(sessions.can_administer)

        menu.aboutToShow.connect(_apply_permissions)

    menu.addSeparator()

    hide_action = QAction("Hide to Tray", menu)
    hide_action.triggered.connect(widget.hide)
    menu.addAction(hide_action)

    quit_action = QAction("Quit CASSANDRA", menu)
    quit_action.triggered.connect(widget.close)
    menu.addAction(quit_action)

    tray.setContextMenu(menu)

    def _on_tray_activated(reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            if widget.isVisible() and not widget.isMinimized():
                widget.raise_()
                widget.activateWindow()
            else:
                widget.restore_and_focus()

    tray.activated.connect(_on_tray_activated)
    widget.hide_to_tray_requested.connect(widget.hide)

    tray.show()
    logger.info("System tray icon initialized.")
    return tray


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse desktop launcher CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Launch the CASSANDRA local AI desktop companion."
    )
    parser.add_argument(
        "--start-compact",
        action="store_true",
        help="Start in compact floating bubble mode instead of expanded panel mode.",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Disable system tray icon integration.",
    )
    parser.add_argument(
        "--auto-close-ms",
        type=int,
        default=0,
        help="Optional timer in milliseconds to close cleanly (used for smoke tests).",
    )
    parser.add_argument(
        "--smoke-prompt",
        type=str,
        default="",
        help=(
            "Optional synthetic prompt for end-to-end live GUI smoke testing: sends one "
            "message as an unknown speaker, so no memory is read or stored, waits for the "
            "local response, and closes cleanly."
        ),
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="",
        help=(
            "Optional custom SQLite database path (defaults to data/cassandra.db; "
            "useful for isolated smoke tests without touching personal data)."
        ),
    )
    parser.add_argument(
        "--skip-preload",
        action="store_true",
        help="Skip eager startup model preloading and start in lazy mode (testing/fallback).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Run the CASSANDRA floating desktop application with lazy local inference."""
    args = parse_args(argv)
    configure_logging(verbose=args.verbose)

    config = load_app_config()
    if args.start_compact:
        config.setdefault("window", {})["initial_mode"] = WindowMode.COMPACT.value

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(str(config.get("app_name", "CASSANDRA")))
    app.setQuitOnLastWindowClosed(False)

    icon = create_app_icon()
    app.setWindowIcon(icon)

    widget = FloatingWidget(config=config)
    widget.setWindowIcon(icon)

    # Unified local SQLite store (data/cassandra.db): feedback, registry & monitoring
    data_dir = PROJECT_ROOT / str(config.get("paths", {}).get("data_dir", "data"))
    feedback_dir = PROJECT_ROOT / str(
        config.get("paths", {}).get("feedback_dir", "data/feedback")
    )
    monitoring_dir = PROJECT_ROOT / str(
        config.get("monitoring", {}).get(
            "monitoring_export_dir",
            config.get("paths", {}).get("monitoring_dir", "data/monitoring"),
        )
    )
    db_path = (
        Path(args.db_path.strip())
        if args.db_path and args.db_path.strip()
        else (data_dir / "cassandra.db")
    )

    # Empty until the first session starts. Personal queries fail while it is empty.
    profile_context = ProfileContext()
    experience_store = ExperienceStore(db_path=db_path, profile_context=profile_context)
    model_registry = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
    model_registry.sync_from_config(config, prune_unlisted=True)
    model_monitor = ModelMonitor(
        db_path=db_path,
        privacy_mode=bool(config.get("monitoring", {}).get("privacy_mode", True)),
        default_export_dir=monitoring_dir,
        registry=model_registry,
    )

    # Personal Memory & Adaptive Greeting (unified SQLite data/cassandra.db)
    mem_cfg = config.get("memory", {})
    greet_cfg = config.get("adaptive_greeting", {})
    memory_policy = MemoryPolicy(
        min_confidence=float(mem_cfg.get("min_confidence", 0.65))
    )
    memory_manager = MemoryManager(
        db_path=db_path,
        policy=memory_policy,
        default_temp_expiry_days=int(mem_cfg.get("temp_memory_expiry_days", 7)),
        auto_memory_enabled_default=bool(mem_cfg.get("auto_memory_enabled", True)),
        adaptive_greeting_enabled_default=bool(greet_cfg.get("enabled", True)),
        greeting_cooldown_minutes_default=int(greet_cfg.get("cooldown_minutes", 180)),
        profile_context=profile_context,
    )
    memory_extractor = MemoryExtractor(
        manager=memory_manager,
        policy=memory_policy,
        min_confidence=float(mem_cfg.get("min_confidence", 0.65)),
    )
    memory_retriever = MemoryRetriever(
        manager=memory_manager,
        ranker=MemoryRanker(),
        top_k=int(mem_cfg.get("top_k_retrieval", 4)),
        max_context_tokens=int(mem_cfg.get("max_context_tokens", 220)),
    )
    greeting_engine = AdaptiveGreetingEngine(
        memory_manager=memory_manager,
        static_fallback_message=str(
            config.get("welcome_message", DEFAULT_CONFIG["welcome_message"])
        ),
    )
    startup_cfg = (
        config.get("startup", {})
        if isinstance(config.get("startup"), dict)
        else {}
    )
    preload_on_launch = bool(startup_cfg.get("preload_on_launch", True)) and (
        not bool(args.skip_preload)
    )

    # Lazy local inference controller bound to active registered model (no eager GPU load)
    model_loader = get_shared_model_loader(config)
    profile_catalog = ModelProfileCatalog.from_app_config(config, project_root=PROJECT_ROOT)
    llama_backend = LlamaCppBackend.from_app_config(config, project_root=PROJECT_ROOT)
    startup_profile = profile_catalog.resolve_startup_profile()
    active_model = startup_profile.to_model_version(active_status=True)
    fallback_model = (
        profile_catalog.fallback_profile.to_model_version(active_status=True)
        if profile_catalog.fallback_profile.model_id != startup_profile.model_id
        else model_registry.get_fallback_model(config)
    )

    # Safe read-only local tool orchestrator (policy-gated, bounded <= 3 rounds)
    lc_cfg = config.get("llama_cpp", {})
    default_tools = [
        ToolDefinition(
            name="get_local_datetime",
            description="Mengambil tanggal, hari, dan waktu lokal saat ini di komputer pengguna.",
            parameters_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda _args: {
                "local_iso": datetime.now().isoformat(timespec="seconds"),
                "date": datetime.now().strftime("%Y-%m-%d"),
                "time": datetime.now().strftime("%H:%M"),
            },
            read_only=True,
        ),
    ]
    tool_orchestrator = ToolOrchestrator(
        tools=default_tools,
        policy=ToolPolicy(
            allowed_tool_names=("get_local_datetime",),
            max_rounds=int(lc_cfg.get("max_tool_rounds", 3)),
            allow_parallel_tool_calls=False,
        ),
    )

    engine = InferenceEngine.from_config(
        model_loader=model_loader,
        config=config,
        monitor=model_monitor,
        memory_retriever=memory_retriever,
        llama_backend=llama_backend,
        registry=model_registry,
        fallback_version=fallback_model,
        tool_orchestrator=tool_orchestrator,
        profile_catalog=profile_catalog,
    )

    # M6 Local Multimodal Knowledge RAG + Hybrid Personal Memory Vector Index + Opt-In Exa
    gpu_gate = PriorityGpuGate()
    vision_service = QwenVisionService(llama_backend, gpu_gate=gpu_gate)
    rag_db_path = data_dir / "rag_index.db"
    rag_store = RagIndexStore(db_path=rag_db_path, backend_mode="auto")

    emb_gguf = PROJECT_ROOT / "models" / "gguf" / "embeddings" / "embeddinggemma-300M-Q8_0.gguf"
    embedding_client: Optional[LlamaCppEmbeddingClient] = None
    if emb_gguf.is_file():
        embedding_client = LlamaCppEmbeddingClient(
            EmbeddingServerConfig(
                model_path=str(emb_gguf),
                model_key="embeddinggemma-300m",
                binary_path=str(lc_cfg.get("binary_path", "tools/llama.cpp/llama-server.exe")),
                host="127.0.0.1",
                port=12346,
                threads=6,
                min_free_ram_mb=384.0,
                idle_unload_seconds=180.0,
            ),
            project_root=PROJECT_ROOT,
        )
        memory_retriever.attach_hybrid_vector_index(
            rag_store=rag_store,
            embedding_backend=embedding_client,
        )

    knowledge_dir = data_dir / "knowledge"
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    multimodal_ingestor = MultimodalKnowledgeIngestor(
        rag_store,
        embedding_backend=embedding_client,
        vision_service=vision_service,
        knowledge_root=knowledge_dir,
        assets_cache_root=data_dir / "rag_assets",
    )
    exa_vault = ExaApiKeyVault(secrets_path=data_dir / "rag_secrets.json")
    exa_provider = ExaSearchProvider(
        config=ExaConfig.from_app_config(config),
        key_vault=exa_vault,
        vision_service=vision_service,
    )

    class _ExaConfirmBridge(QObject):
        """Thread-safe GUI confirmation bridge for Exa ask-every-time mode."""

        _ask_signal = Signal(str, str, object)

        def __init__(self, parent_widget: QWidget) -> None:
            super().__init__(parent_widget)
            self._parent_widget = parent_widget
            self._ask_signal.connect(
                self._show_prompt_on_gui_thread,
                Qt.ConnectionType.QueuedConnection,
            )

        def _show_prompt_on_gui_thread(
            self, tool_name: str, preview: str, state: dict[str, Any]
        ) -> None:
            try:
                res = QMessageBox.question(
                    self._parent_widget,
                    "Konfirmasi Pencarian Web Eksternal (Exa)",
                    f"Izinkan CASSANDRA menjalankan {tool_name} ke https://api.exa.ai?\n\n"
                    f"Query/URL tersanitasi (tanpa data pribadi):\n{preview[:260]}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                state["approved"] = res == QMessageBox.StandardButton.Yes
            except Exception:
                state["approved"] = False
            finally:
                state["event"].set()

        def confirm(self, tool_name: str, preview: str) -> bool:
            if QThread.currentThread() == app.thread():
                state: dict[str, Any] = {"event": threading.Event(), "approved": False}
                self._show_prompt_on_gui_thread(tool_name, preview, state)
                return bool(state["approved"])
            state = {"event": threading.Event(), "approved": False}
            self._ask_signal.emit(tool_name, preview, state)
            state["event"].wait(timeout=60.0)
            return bool(state["approved"])

    exa_confirm_bridge = _ExaConfirmBridge(widget)

    rag_orchestrator = AgenticRagOrchestrator(
        rag_store=rag_store,
        embedding_backend=embedding_client,
        memory_manager=memory_manager,
        exa_provider=exa_provider,
        confirmation_callback=exa_confirm_bridge.confirm,
    )
    # Register structured EXA-TOOLS-1 (`exa_search`, `exa_get_contents`) on ToolOrchestrator via ToolPolicy
    exa_tool_budget = ExaTurnBudget()
    exa_search_tool, exa_contents_tool = build_exa_tool_definitions(
        exa_provider,
        private_terms_supplier=rag_orchestrator._collect_private_terms,
        turn_budget=exa_tool_budget,
        confirmation_callback=exa_confirm_bridge.confirm,
    )
    tool_orchestrator.register_tool(exa_search_tool)
    tool_orchestrator.register_tool(exa_contents_tool)
    tool_orchestrator.add_turn_reset_hook(exa_tool_budget.reset)
    tool_orchestrator._policy = ToolPolicy(
        allowed_tool_names=("get_local_datetime", "exa_search", "exa_get_contents"),
        max_rounds=int(lc_cfg.get("max_tool_rounds", 3)),
        allow_parallel_tool_calls=False,
    )
    engine.attach_rag_orchestrator(rag_orchestrator, gpu_gate=gpu_gate)
    widget.chat_panel.set_external_search_active(exa_provider.is_configured)
    if active_model is not None:
        try:
            engine.configure_active_version(active_model)
        except Exception as exc:
            logger.warning(
                "Could not configure active model '%s' (%s); keeping fallback.",
                active_model.model_id,
                exc,
            )
            if fallback_model is not None:
                engine.configure_active_version(fallback_model)
        widget.chat_panel.set_model_loaded(
            False,
            detail=(
                f"Siap · {engine.active_model_id} "
                f"({engine.active_backend_name}, belum dimuat)"
            ),
        )
    controller = ChatSessionController(
        chat_panel=widget.chat_panel,
        engine=engine,
        registry=model_registry,
        config=config,
        memory_extractor=memory_extractor,
        profile_context=profile_context,
        profile_catalog=profile_catalog,
        parent=widget,
    )
    controller.sync_chat_panel_runtime_badge()

    feedback_collector = FeedbackCollector(store=experience_store)
    dataset_builder = DatasetBuilder(
        store=experience_store,
        default_export_dir=feedback_dir / "exports",
    )
    feedback_controller = FeedbackUIController(
        chat_panel=widget.chat_panel,
        collector=feedback_collector,
        builder=dataset_builder,
        parent=widget,
    )
    sessions = SpeakerSessionManager(
        widget=widget,
        memory_manager=memory_manager,
        controller=controller,
        feedback_collector=feedback_collector,
        parent=widget,
    )

    active_monitor_dlg: list[Optional[ModelMonitoringDialog]] = [None]

    def _open_monitoring_dialog() -> None:
        if not sessions.can_administer:
            return
        if active_monitor_dlg[0] is not None and active_monitor_dlg[0].isVisible():
            active_monitor_dlg[0].refresh_dashboard()
            active_monitor_dlg[0].raise_()
            active_monitor_dlg[0].activateWindow()
            return
        dlg = ModelMonitoringDialog(
            monitor=model_monitor,
            registry=model_registry,
            model_loader=model_loader,
            engine=engine,
            profile_catalog=profile_catalog,
            on_switch_requested=controller.request_switch_model,
            on_unload_requested=controller.request_unload,
            on_remember_selection_changed=lambda rem, mid: profile_catalog.save_remembered_selection(
                remember=rem, model_id=mid
            ),
            parent=widget,
        )
        controller.model_switched.connect(dlg.handle_switch_completed)
        controller.model_unloaded.connect(dlg.refresh_dashboard)
        controller.switch_status_updated.connect(dlg.show_notification)
        active_monitor_dlg[0] = dlg
        try:
            dlg.exec()
        finally:
            for sig, slot in (
                (controller.model_switched, dlg.handle_switch_completed),
                (controller.model_unloaded, dlg.refresh_dashboard),
                (controller.switch_status_updated, dlg.show_notification),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            active_monitor_dlg[0] = None

    widget.chat_panel.monitoring_requested.connect(_open_monitoring_dialog)

    memory_export_dir = PROJECT_ROOT / str(
        mem_cfg.get("memory_export_dir", "data/memory")
    )
    active_memory_dlg: list[Optional[MemoryManagementDialog]] = [None]

    def _open_memory_dialog() -> None:
        if not sessions.can_open_personal_data:
            return
        if active_memory_dlg[0] is not None and active_memory_dlg[0].isVisible():
            active_memory_dlg[0].refresh_memories()
            active_memory_dlg[0].raise_()
            active_memory_dlg[0].activateWindow()
            return
        dlg = MemoryManagementDialog(
            memory_manager=memory_manager,
            export_dir=memory_export_dir,
            parent=widget,
            memory_retriever=memory_retriever,
        )
        dlg.people_requested.connect(sessions.open_people)
        dlg.people_requested.connect(dlg.refresh_memories)
        dlg.own_data_erased.connect(sessions.restart)
        active_memory_dlg[0] = dlg
        try:
            dlg.exec()
        finally:
            active_memory_dlg[0] = None

    widget.chat_panel.memory_requested.connect(_open_memory_dialog)

    active_knowledge_dlg: list[Optional[KnowledgeRagDialog]] = [None]

    def _save_exa_toggle_to_config(enabled_flag: bool, ask_flag: bool) -> None:
        config.setdefault("hybrid_rag", {})["external_search_enabled"] = bool(enabled_flag)
        config["hybrid_rag"]["ask_every_time"] = bool(ask_flag)
        config["hybrid_rag"]["provider"] = "exa" if enabled_flag else "none"
        try:
            if DEFAULT_CONFIG_PATH.is_file():
                disk_cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
                disk_cfg.setdefault("hybrid_rag", {})["external_search_enabled"] = bool(enabled_flag)
                disk_cfg["hybrid_rag"]["ask_every_time"] = bool(ask_flag)
                disk_cfg["hybrid_rag"]["provider"] = "exa" if enabled_flag else "none"
                DEFAULT_CONFIG_PATH.write_text(
                    json.dumps(disk_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
                )
        except Exception as exc:
            logger.warning("Could not persist hybrid_rag toggle to app_config.json: %s", exc)

    def _open_knowledge_dialog() -> None:
        if not sessions.can_administer:
            return
        if active_knowledge_dlg[0] is not None and active_knowledge_dlg[0].isVisible():
            active_knowledge_dlg[0].refresh_all()
            active_knowledge_dlg[0].raise_()
            active_knowledge_dlg[0].activateWindow()
            return
        dlg = KnowledgeRagDialog(
            rag_store=rag_store,
            ingestor=multimodal_ingestor,
            memory_manager=memory_manager,
            embedding_backend=embedding_client,
            vision_service=vision_service,
            exa_provider=exa_provider,
            rag_orchestrator=rag_orchestrator,
            on_save_exa_config=_save_exa_toggle_to_config,
            profile_context=profile_context,
            parent=widget,
        )
        dlg.external_search_state_changed.connect(widget.chat_panel.set_external_search_active)
        active_knowledge_dlg[0] = dlg
        try:
            dlg.exec()
        finally:
            active_knowledge_dlg[0] = None

    widget.chat_panel.knowledge_requested.connect(_open_knowledge_dialog)

    def _on_memory_updated_refresh_dialog(_batch: object) -> None:
        if active_memory_dlg[0] is not None and active_memory_dlg[0].isVisible():
            try:
                active_memory_dlg[0].refresh_memories()
            except Exception:
                pass

    controller.memory_updated.connect(_on_memory_updated_refresh_dialog)

    tray: Optional[QSystemTrayIcon] = None
    if not args.no_tray:
        tray = create_tray_icon(
            app=app,
            widget=widget,
            icon=icon,
            controller=controller,
            feedback_controller=feedback_controller,
            open_monitoring_cb=_open_monitoring_dialog,
            open_memory_cb=_open_memory_dialog,
            open_knowledge_cb=_open_knowledge_dialog,
            sessions=sessions,
        )

    smoke_exit_code = [0]
    startup_manager: Optional[StartupManager] = None

    def _schedule_smoke_prompt() -> None:
        if not args.smoke_prompt.strip():
            return
        smoke_prompt = args.smoke_prompt.strip()
        QTimer.singleShot(250, lambda: widget.chat_panel.submit_text(smoke_prompt))

    if args.smoke_prompt.strip():
        def _on_smoke_done(result: object) -> None:
            if isinstance(result, InferenceResult):
                logger.info(
                    "Smoke prompt completed | used_model=%s latency=%.1f ms gen_tok=%d peak_vram=%s MiB",
                    result.used_model,
                    result.latency_ms,
                    result.generated_tokens,
                    result.peak_vram_mb,
                )
                print(f"[SMOKE_RESPONSE] {result.response_text}")
            QTimer.singleShot(300, widget.close)

        def _on_smoke_failed(err: str) -> None:
            logger.error("Smoke prompt failed: %s", err)
            smoke_exit_code[0] = 2
            QTimer.singleShot(300, widget.close)

        controller.turn_completed.connect(_on_smoke_done)
        controller.turn_failed.connect(_on_smoke_failed)

    # CASSANDRA belongs to one person, so the app opens as its owner without asking
    session = sessions.start(identified=not args.smoke_prompt.strip())

    if preload_on_launch:
        if hasattr(widget.startup_screen, "set_model_hint"):
            widget.startup_screen.set_model_hint(startup_profile.display_name)
        widget.show_startup_screen()
        startup_manager = StartupManager(
            engine=engine,
            memory_manager=memory_manager,
            greeting_engine=greeting_engine,
            session=session,
            config=config,
            project_root=PROJECT_ROOT,
            parent=widget,
        )

        def _on_startup_stage(idx: int, total: int, code: str, msg: str) -> None:
            widget.startup_screen.set_stage(idx, total, code, msg)

        def _on_startup_ready(result: object) -> None:
            if isinstance(result, StartupResult):
                controller.sync_chat_panel_runtime_badge(
                    notice_override=getattr(result, "fallback_notice", None)
                )
                if (
                    result.greeting_result is not None
                    and result.greeting_result.should_display
                    and result.greeting_result.message
                ):
                    widget.chat_panel.set_adaptive_greeting(
                        result.greeting_result.message
                    )
                    print(f"[STARTUP_GREETING] {result.greeting_result.message}")
                print(
                    f"[STARTUP_READY] total_ms={result.total_startup_ms:.1f} "
                    f"warmup_ms={result.warmup_latency_ms:.1f} "
                    f"offload={result.offloaded_layers}/{result.total_layers}"
                )
            widget.startup_screen.set_ready("CASSANDRA siap menemanimu.")
            widget.show_chat_panel()
            _schedule_smoke_prompt()

        def _on_startup_failed(user_msg: str, category: str, diag: str) -> None:
            widget.startup_screen.set_error(user_msg, category, diag)
            if args.smoke_prompt.strip():
                logger.error("Startup preload failed during smoke test: %s", user_msg)
                smoke_exit_code[0] = 2
                QTimer.singleShot(300, widget.close)

        startup_manager.stage_changed.connect(
            _on_startup_stage, Qt.ConnectionType.QueuedConnection
        )
        startup_manager.startup_succeeded.connect(
            _on_startup_ready, Qt.ConnectionType.QueuedConnection
        )
        startup_manager.startup_failed.connect(
            _on_startup_failed, Qt.ConnectionType.QueuedConnection
        )
        widget.startup_screen.retry_requested.connect(startup_manager.retry)
    else:
        greeting = greeting_engine.generate_greeting(session_id=session.session_id)
        if greeting.should_display:
            widget.chat_panel.set_adaptive_greeting(greeting.message)
        _schedule_smoke_prompt()

    def _shutdown() -> None:
        if startup_manager is not None:
            startup_manager.cancel_and_cleanup(stop_runtime=False, timeout_s=5.0)
        should_unload = (
            engine.is_model_loaded
            or model_loader.is_loaded
            or llama_backend.server_manager.is_process_alive
        )
        controller.shutdown(timeout_ms=8000, unload_model=should_unload)
        if embedding_client is not None:
            try:
                embedding_client.unload()
            except Exception:
                pass
        sessions.shutdown()
        if should_unload:
            reset_shared_model_loader()
        if tray is not None:
            tray.hide()
        app.quit()

    widget.close_requested.connect(_shutdown)
    widget.show()
    logger.info(
        "CASSANDRA launched (mode=%s, always_on_top=%s, active_model=%s, backend=%s, preload=%s).",
        widget.mode.value,
        widget.is_always_on_top,
        engine.active_model_id,
        engine.active_backend_name,
        preload_on_launch,
    )

    if startup_manager is not None:
        # Start preload immediately after the first GUI paint frame renders
        QTimer.singleShot(40, startup_manager.start)

    if args.auto_close_ms and args.auto_close_ms > 0:
        logger.info("Scheduled auto-close smoke timer: %d ms.", args.auto_close_ms)
        QTimer.singleShot(args.auto_close_ms, widget.close)

    exit_code = int(app.exec())
    final_code = smoke_exit_code[0] if smoke_exit_code[0] != 0 else exit_code
    logger.info("CASSANDRA exited cleanly with code %d.", final_code)
    return final_code


if __name__ == "__main__":
    sys.exit(main())
