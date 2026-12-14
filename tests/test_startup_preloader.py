"""Comprehensive M5.2 Startup Experience & Model Preloading test suite (14 requirements).

Verifies all startup invariants off-GPU using deterministic fakes + live PySide6
event loop processing (native Python threading.Thread, GUI responsiveness ticks,
8 real stages, no fake percentages, single llama-server start, single silent
warm-up, dynamic greeting safety, chat input lock/unlock, retry without
duplicate server, clean mid-startup cancel with zero orphans, and fast preloaded
first-message inference without reload).
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_manager import MemoryManager
from core.adaptive_greeting import AdaptiveGreetingEngine, GreetingMode
from core.backends.base_backend import BackendGenerateRequest, BackendGenerateResponse
from core.llama_server_manager import LlamaServerStartupError
from core.startup_manager import (
    STARTUP_STAGE_SEQUENCE,
    StartupManager,
    StartupResult,
    StartupStage,
)
from desktop.ui.floating_widget import FloatingWidget


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


def _pump_events_until(
    app: QApplication,
    predicate: Any,
    *,
    timeout_s: float = 5.0,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


class _FakeServerManager:
    def __init__(
        self,
        *,
        load_delay_s: float = 0.08,
        fail_attempts: int = 0,
        fail_error_msg: str = "Simulated llama-server startup failure",
        healthy: bool = True,
    ) -> None:
        self._popen_factory = object()  # Skip real disk binary checks in unit tests
        self.load_delay_s = load_delay_s
        self.fail_attempts = fail_attempts
        self.fail_error_msg = fail_error_msg
        self.healthy = healthy
        self.start_calls = 0
        self.stop_calls = 0
        self._alive = False
        self.offloaded_layers: Optional[int] = 25
        self.total_layers: Optional[int] = 25
        self.config = type("Cfg", (), {"binary_path": "fake", "model_path": "fake"})()

    @property
    def is_process_alive(self) -> bool:
        return self._alive

    def check_health(self, timeout_s: float = 2.0) -> tuple[bool, str]:
        _ = timeout_s
        if self._alive and self.healthy:
            return True, "ok"
        return False, "models_empty"

    def recent_log_lines(self, limit: int = 12) -> list[str]:
        _ = limit
        return ["llama-server fake log: offloaded 25/25 layers to GPU"]


class _FakeLlamaBackend:
    def __init__(
        self,
        server_manager: _FakeServerManager,
        *,
        greeting_reply: str = "Halo Bagus, gimana kabarmu hari ini?",
        warmup_delay_s: float = 0.03,
    ) -> None:
        self.server_manager = server_manager
        self.greeting_reply = greeting_reply
        self.warmup_delay_s = warmup_delay_s
        self.is_loaded = False
        self.load_calls = 0
        self.unload_calls = 0
        self.generate_calls: list[BackendGenerateRequest] = []

    def load(self) -> None:
        self.load_calls += 1
        self.server_manager.start_calls += 1
        self.server_manager._alive = True
        time.sleep(self.server_manager.load_delay_s)
        if self.load_calls <= self.server_manager.fail_attempts:
            raise LlamaServerStartupError(self.server_manager.fail_error_msg)
        self.is_loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        if self.server_manager._alive:
            self.server_manager.stop_calls += 1
        self.server_manager._alive = False
        self.is_loaded = False

    def generate(self, req: BackendGenerateRequest) -> BackendGenerateResponse:
        self.generate_calls.append(req)
        time.sleep(self.warmup_delay_s)
        user_text = str(req.messages[-1].get("content", "")) if req.messages else ""
        if "Tes kesiapan" in user_text:
            content = "Siap."
        else:
            content = self.greeting_reply
        return BackendGenerateResponse(
            content=content,
            prompt_tokens=24,
            generated_tokens=8,
            latency_ms=30.0,
            tokens_per_second=65.0,
            device="cuda:llama.cpp",
            dtype="Q4_K_M",
            runtime_backend="llama.cpp",
        )


class _FakeEngine:
    def __init__(self, llama_backend: _FakeLlamaBackend) -> None:
        self.llama_backend = llama_backend
        self.active_model_id = "qwen35-2b-q4-k-m"
        self.active_backend_name = "llama.cpp"

    @property
    def is_model_loaded(self) -> bool:
        return self.llama_backend.is_loaded

    def load_active_model(self) -> None:
        if not self.llama_backend.is_loaded:
            self.llama_backend.load()

    def unload_active_model(self) -> None:
        self.llama_backend.unload()


def test_startup_full_8_stages_responsive_gui_native_thread_single_warmup_and_input_gating(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Tests 1–10 & 14: Animated screen, UI responsiveness, off-GUI Python thread, 8 stages,
    no fake percentages, single start, single silent warm-up, dynamic greeting, input gating, no reload."""
    mgr = MemoryManager(db_path=tmp_path / "startup.db")
    mgr.longitudinal.set_full_name("Bagus Pratama Putra")
    mgr.longitudinal.set_preferred_name("Bagus")
    # Seed a sensitive ex-partner conflict thread AND a DPAPI address -> MUST NOT appear in greeting!
    p_ex, _ = mgr.longitudinal.upsert_person(
        canonical_name="Dina", relationship_to_user="ex_partner", relationship_status="ended"
    )
    mgr.longitudinal.upsert_thread(
        topic="relationship_conflict",
        title="Konflik mantan Dina",
        last_known_context="Debat kemarin malam.",
        people_ids=[p_ex.person_id],
        sensitive_for_greeting=True,
    )
    mgr.longitudinal.save_sensitive_record(
        record_type="home_address",
        label="Alamat Rumah",
        plaintext_value="Jl. Melati No. 12, Semarang",
        explicit_user_request=True,
    )

    srv = _FakeServerManager(load_delay_s=0.18)
    llama = _FakeLlamaBackend(
        srv, greeting_reply="Halo Bagus, semoga harimu tenang. Ada yang ingin kamu ceritakan?"
    )
    engine = _FakeEngine(llama)
    greeter = AdaptiveGreetingEngine(memory_manager=mgr)

    widget = FloatingWidget()
    widget.show_startup_screen()
    widget.show()

    # Requirement 1 & 10: Startup screen visible immediately, chat input strictly DISABLED before ready
    assert widget.is_showing_startup is True
    assert widget.startup_screen.is_animating is True
    assert widget.chat_panel.startup_ready is False
    assert widget.chat_panel.input_enabled is False
    assert widget.chat_panel.submit_text("Pesan terlalu cepat") is False

    # Requirement 2: Measure real GUI event-loop responsiveness ticks during background load
    gui_ticks = [0]
    heartbeat = QTimer()
    heartbeat.setInterval(15)
    heartbeat.timeout.connect(lambda: gui_ticks.__setitem__(0, gui_ticks[0] + 1))
    heartbeat.start()

    stages_seen: list[str] = []
    ready_results: list[StartupResult] = []
    failed_events: list[tuple[str, str, str]] = []

    startup_mgr = StartupManager(
        engine=engine,
        memory_manager=mgr,
        greeting_engine=greeter,
        session=mgr.profiles.start_session(mgr.active_profile.profile_id),
        config={"startup": {"warmup_max_tokens": 8, "dynamic_greeting_enabled": True}},
        gpu_probe=lambda: (6144.0, 2100.0, 4044.0),
    )

    def _on_stage(idx: int, total: int, code: str, msg: str) -> None:
        stages_seen.append(code)
        widget.startup_screen.set_stage(idx, total, code, msg)
        # Never fabricate fake percentages like "80%" or "90%" in status text!
        assert "%" not in widget.startup_screen.status_message
        assert "%" not in widget.startup_screen._stage_badge.text()

    def _on_ready(res: object) -> None:
        assert isinstance(res, StartupResult)
        ready_results.append(res)
        if res.greeting_result and res.greeting_result.message:
            widget.chat_panel.set_adaptive_greeting(res.greeting_result.message)
        widget.startup_screen.set_ready()
        widget.show_chat_panel()

    startup_mgr.stage_changed.connect(_on_stage, Qt.ConnectionType.QueuedConnection)
    startup_mgr.startup_succeeded.connect(_on_ready, Qt.ConnectionType.QueuedConnection)
    startup_mgr.startup_failed.connect(
        lambda u, c, d: failed_events.append((u, c, d)), Qt.ConnectionType.QueuedConnection
    )

    main_tid = threading.get_ident()
    assert startup_mgr.start() is True
    assert _pump_events_until(qapp, lambda: len(ready_results) == 1, timeout_s=5.0)
    heartbeat.stop()

    assert failed_events == []
    res = ready_results[0]

    # Requirement 2: GUI event loop remained responsive & animation painted multiple frames
    assert gui_ticks[0] >= 5
    assert widget.startup_screen.animation_frames >= 2

    # Requirement 3: Ran off GUI thread on a native Python threading.Thread
    assert res.worker_thread_id != main_tid

    # Requirement 4: All 8 stages executed in exact order with real measured timings
    expected_codes = [s.value for s, _ in STARTUP_STAGE_SEQUENCE]
    assert stages_seen == expected_codes
    assert set(res.stage_timings_ms.keys()) == set(expected_codes)
    assert res.total_startup_ms > 0

    # Requirement 5 & 7: Single llama-server start, single silent warm-up (NOT in history/memory/UI)
    assert srv.start_calls == 1
    assert startup_mgr.warmup_count == 1
    assert res.warmup_performed is True
    assert widget.chat_panel.get_history() == []
    assert widget.chat_panel.message_count == 0
    assert all(
        "tes kesiapan" not in m.memory_value.lower()
        for m in mgr.list_memories(status="all")
    )

    # Requirement 9: Dynamic greeting uses preferred name ONLY, NEVER full legal name or sensitive/ex-partner
    assert res.greeting_result is not None
    assert res.greeting_result.mode == GreetingMode.DYNAMIC_LLM
    assert "Bagus" in widget.chat_panel.welcome_text
    assert "Bagus Pratama Putra" not in widget.chat_panel.welcome_text
    assert "Dina" not in widget.chat_panel.welcome_text
    assert "Melati" not in widget.chat_panel.welcome_text

    # Requirement 10: Chat input unlocked cleanly after APP_READY & startup animation stopped
    assert widget.is_showing_startup is False
    assert widget.startup_screen.is_animating is False
    assert widget.chat_panel.startup_ready is True
    assert widget.chat_panel.input_enabled is True

    # Requirement 14: Subsequent inference reuses already-loaded model (NO second load!)
    assert engine.is_model_loaded is True
    engine.load_active_model()
    assert llama.load_calls == 1

    widget.close()


def test_startup_failure_recovery_retry_without_duplicate_server(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Tests 11 & 12: Startup failure shows friendly error + diagnostics, cleans partial server,
    and Retry recovers cleanly without duplicate llama-server processes."""
    mgr = MemoryManager(db_path=tmp_path / "retry.db")
    srv = _FakeServerManager(
        load_delay_s=0.04,
        fail_attempts=1,
        fail_error_msg="Simulated CUDA VRAM initialization failure",
    )
    llama = _FakeLlamaBackend(srv, greeting_reply="Halo! Siap ngobrol hari ini?")
    engine = _FakeEngine(llama)
    greeter = AdaptiveGreetingEngine(memory_manager=mgr)

    widget = FloatingWidget()
    widget.show_startup_screen()

    errors: list[tuple[str, str, str]] = []
    ready: list[StartupResult] = []

    startup_mgr = StartupManager(
        engine=engine,
        memory_manager=mgr,
        greeting_engine=greeter,
        session=mgr.profiles.start_session(mgr.active_profile.profile_id),
        gpu_probe=lambda: (6144.0, 2000.0, 4144.0),
    )

    def _on_fail(msg: str, cat: str, diag: str) -> None:
        errors.append((msg, cat, diag))
        widget.startup_screen.set_error(msg, cat, diag)

    def _on_ready(res: object) -> None:
        assert isinstance(res, StartupResult)
        ready.append(res)
        widget.show_chat_panel()

    startup_mgr.startup_failed.connect(_on_fail, Qt.ConnectionType.QueuedConnection)
    startup_mgr.startup_succeeded.connect(_on_ready, Qt.ConnectionType.QueuedConnection)
    widget.startup_screen.retry_requested.connect(startup_mgr.retry)

    # First attempt fails cleanly -> error panel visible, partial server stopped!
    startup_mgr.start()
    assert _pump_events_until(qapp, lambda: len(errors) == 1, timeout_s=5.0)
    assert widget.startup_screen.has_error is True
    assert errors[0][1] == "model_loading_error"
    assert "Simulated CUDA VRAM" in errors[0][2]
    assert srv.is_process_alive is False  # Partial server stopped!
    assert srv.stop_calls == 1
    assert widget.chat_panel.input_enabled is False

    # User clicks Retry -> recovers cleanly without duplicate running server!
    widget.startup_screen._on_retry_clicked()
    assert _pump_events_until(qapp, lambda: len(ready) == 1, timeout_s=5.0)
    assert srv.is_process_alive is True
    assert srv.start_calls == 2  # 1 failed + 1 clean retry
    assert srv.stop_calls == 1   # Failed server was cleanly terminated before retry
    assert widget.is_showing_startup is False
    assert widget.chat_panel.input_enabled is True
    widget.close()


def test_startup_cancel_during_startup_leaves_no_orphan_server(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Test 13: Closing/cancelling while startup is running exits cleanly with zero orphan server."""
    mgr = MemoryManager(db_path=tmp_path / "cancel.db")
    srv = _FakeServerManager(load_delay_s=0.35)
    llama = _FakeLlamaBackend(srv)
    engine = _FakeEngine(llama)
    greeter = AdaptiveGreetingEngine(memory_manager=mgr)

    startup_mgr = StartupManager(
        engine=engine,
        memory_manager=mgr,
        greeting_engine=greeter,
        session=mgr.profiles.start_session(mgr.active_profile.profile_id),
        gpu_probe=lambda: (6144.0, 1000.0, 5144.0),
    )

    ready: list[Any] = []
    startup_mgr.startup_succeeded.connect(ready.append, Qt.ConnectionType.QueuedConnection)

    startup_mgr.start()
    time.sleep(0.06)
    startup_mgr.cancel_and_cleanup(stop_runtime=True, timeout_s=3.0)
    qapp.processEvents()

    assert startup_mgr.is_running is False
    assert startup_mgr.is_ready is False
    assert srv.is_process_alive is False  # Zero orphan llama-server!
    assert ready == []


def test_dynamic_greeting_guard_blocks_full_name_sensitive_leak_and_fabricated_history(
    tmp_path: Path,
) -> None:
    """Dynamic LLM greeting guard rejects unsafe/leaky outputs and falls back safely."""
    mgr = MemoryManager(db_path=tmp_path / "greet_guard.db")
    mgr.longitudinal.set_full_name("Bagus Pratama Putra")
    mgr.longitudinal.set_preferred_name("Bagus")
    greeter = AdaptiveGreetingEngine(memory_manager=mgr)

    # Leaky backend tries to output full legal name -> rejected, safe fallback uses 'Bagus' only!
    leaky_full = _FakeLlamaBackend(
        _FakeServerManager(),
        greeting_reply="Halo Bagus Pratama Putra, senang bertemu lagi!",
    )
    res1 = greeter.generate_dynamic_llm_greeting(
        leaky_full, session_id="s-leak-1", record_timestamp=False
    )
    assert "Bagus Pratama Putra" not in res1.message
    assert "Bagus" in res1.message

    # Leaky backend tries to mention ex-partner / conflict -> rejected!
    leaky_ex = _FakeLlamaBackend(
        _FakeServerManager(),
        greeting_reply="Hai Bagus, gimana soal mantan pacarmu yang kemarin bertengkar?",
    )
    res2 = greeter.generate_dynamic_llm_greeting(
        leaky_ex, session_id="s-leak-2", record_timestamp=False
    )
    assert "mantan" not in res2.message.lower()
    assert "bertengkar" not in res2.message.lower()

    # Second call in SAME session produces NO duplicate greeting
    res_dup = greeter.generate_dynamic_llm_greeting(
        leaky_ex, session_id="s-leak-2", record_timestamp=False
    )
    assert res_dup.should_display is False
    assert res_dup.mode == GreetingMode.SESSION_ALREADY_GREETED
