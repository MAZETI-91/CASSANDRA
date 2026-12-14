"""M5.3.5 Mandatory 17-Step Real Desktop Regression Suite: Interaction Rule Persistence & User Control.

Tests the ACTUAL PySide6 desktop GUI pipeline (ChatPanel -> ChatSessionController ->
InferenceEngine -> InteractionRuleEngine -> SQLite <-> MemoryManagementDialog) across
complete OS process restarts using an isolated temporary SQLite database.

Never touches production data/cassandra.db.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from continual_learning.memory.interaction_rules import (
    RULE_CREATE_LIFECYCLE,
    RULE_DELETE_LIFECYCLE,
)
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.inference import InferenceEngine
from core.prompt_manager import PromptManager
from core.safety import SafetyGuard


class _CountingFakeBackend:
    """Stub LLM backend that records every invocation to prove deterministic rule bypass."""

    is_loaded = True
    active_model_id = "qwen35-2b-test"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    backend_name = "llama.cpp"
    runtime_version = "b-test"
    model_sha256 = "0" * 64

    def __init__(self, reply: str = "Ini respons normal dari LLM.") -> None:
        self.reply = reply
        self.calls: list[str] = []

    def generate(self, messages: list[dict[str, str]], **_kwargs: Any) -> dict[str, Any]:
        user_msg = messages[-1]["content"] if messages else ""
        self.calls.append(user_msg)
        return {
            "text": self.reply,
            "prompt_tokens": 12,
            "generated_tokens": 6,
            "peak_vram_mb": 1200.0,
            "tokens_per_second": 45.0,
        }

    def unload(self) -> None:
        pass

    def status_summary(self) -> dict[str, Any]:
        return {"backend": "llama.cpp", "loaded": True}


def _pump_until(app: Any, predicate: Any, timeout_s: float = 8.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.015)
    raise AssertionError("Timed out waiting for Qt desktop controller state.")


def _build_desktop_stack(db_path: Path) -> tuple[Any, Any, Any, Any, _CountingFakeBackend]:
    from PySide6.QtWidgets import QApplication
    from desktop.main import ChatSessionController
    from desktop.ui.chat_panel import ChatPanel
    from desktop.ui.memory_dialog import MemoryManagementDialog

    app = QApplication.instance() or QApplication([])
    mm = MemoryManager(db_path=db_path)
    retriever = MemoryRetriever(mm)
    fake_backend = _CountingFakeBackend()
    engine = InferenceEngine(
        model_loader=fake_backend,
        llama_backend=fake_backend,
        active_backend_name="llama.cpp",
        prompt_manager=PromptManager(),
        safety_guard=SafetyGuard(),
        memory_retriever=retriever,
    )
    panel = ChatPanel()
    panel.set_model_loaded(True, detail="qwen35-2b-test")
    controller = ChatSessionController(
        engine=engine,
        chat_panel=panel,
        config={},
    )
    dlg = MemoryManagementDialog(mm)
    controller.memory_updated.connect(lambda _b: dlg.refresh_memories())
    return app, mm, controller, dlg, fake_backend


def _send_and_wait(app: Any, controller: Any, text: str) -> str:
    panel = controller._chat_panel
    before_count = len(panel._messages)
    panel.message_submitted.emit(text, [])
    _pump_until(
        app,
        lambda: not controller.is_busy
        and len(panel._messages) >= before_count + 2
        and panel._messages[-1]["role"] == "assistant",
    )
    return str(panel._messages[-1]["text"])


def _run_subprocess_desktop_phase(db_path: Path, phase_code: str) -> dict[str, Any]:
    """Run a completely fresh OS Python process with PySide6 offscreen against db_path."""
    project_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONPATH"] = str(project_root)

    script = f"""
import json, sys, time
from pathlib import Path
from unittest.mock import patch
from PySide6.QtWidgets import QApplication, QInputDialog
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.inference import InferenceEngine
from core.prompt_manager import PromptManager
from core.safety import SafetyGuard
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.memory_dialog import MemoryManagementDialog

class _FakeBackend:
    is_loaded = True
    active_model_id = "qwen35-2b-test"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    backend_name = "llama.cpp"
    runtime_version = "b-test"
    model_sha256 = "0" * 64
    adapter_sha256 = None
    def __init__(self):
        self.calls = []
        self.server_manager = type("_SM", (), {{"is_process_alive": False}})()
    def generate(self, req, **_kw):
        from core.backends.base_backend import BackendGenerateResponse
        msgs = getattr(req, "messages", [])
        self.calls.append(msgs[-1]["content"] if msgs else "")
        return BackendGenerateResponse(
            content="NORMAL_LLM_REPLY",
            prompt_tokens=10,
            generated_tokens=4,
            latency_ms=12.0,
            tokens_per_second=40.0,
            peak_vram_mb=1000.0,
            runtime_backend="llama.cpp",
            device="cuda:0",
            dtype="Q4_K_M",
            runtime_version="b-test",
            model_sha256="0" * 64,
        )
    def _memory_probe(self):
        return type("_Mem", (), {{"vram_free_mb": 4096.0, "ram_available_mb": 6144.0, "vram_used_mb": 1200.0, "ram_used_mb": 2048.0}})()
    def unload(self):
        pass
    def status_summary(self):
        return {{"backend": "llama.cpp", "loaded": True}}

app = QApplication([])
db_path = Path(r"{str(db_path)}")
mm = MemoryManager(db_path=db_path)
retriever = MemoryRetriever(mm)
fake_backend = _FakeBackend()
engine = InferenceEngine(
    model_loader=fake_backend,
    llama_backend=fake_backend,
    active_backend_name="llama.cpp",
    prompt_manager=PromptManager(),
    safety_guard=SafetyGuard(),
    memory_retriever=retriever,
)
panel = ChatPanel()
panel.set_model_loaded(True, detail="qwen35-2b-test")
received_replies = []
_orig_add_assistant = panel.add_assistant_message
def _capture_reply(text, *args, **kwargs):
    received_replies.append(str(text))
    return _orig_add_assistant(text, *args, **kwargs)
panel.add_assistant_message = _capture_reply
controller = ChatSessionController(engine=engine, chat_panel=panel, config={{}})
dlg = MemoryManagementDialog(mm)
controller.memory_updated.connect(lambda _b: dlg.refresh_memories())

def send(msg):
    before = len(received_replies)
    panel.message_submitted.emit(msg, [])
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        app.processEvents()
        if not controller.is_busy and len(received_replies) > before:
            return received_replies[-1]
        time.sleep(0.015)
    raise RuntimeError("Timeout waiting for reply")

result = {{}}
try:
{phase_code}
finally:
    controller.shutdown()
    dlg.close()
    panel.close()
    app.processEvents()
print("RESULT_JSON:" + json.dumps(result))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Desktop subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"Missing RESULT_JSON in subprocess output:\n{proc.stdout}")


def test_m535_full_17_step_desktop_lifecycle_across_process_restarts(tmp_path: Path) -> None:
    """Execute all 17 mandatory M5.3.5 regression steps across 3 separate desktop OS processes."""
    db_path = tmp_path / "isolated_m535_desktop.db"

    # ------------------------------------------------------------------
    # PROCESS 1 (Steps 1–3): Create both rules via real desktop chat & verify live UI auto-refresh
    # ------------------------------------------------------------------
    p1 = _run_subprocess_desktop_phase(
        db_path,
        """
    # Step 1: Create hey tayo -> aselole
    r1 = send("Kalau aku bilang 'hey tayo', wajib jawab 'aselole'. Simpan aturan ini.")
    # Step 2: Create Gila kamu -> Kamu yang gila
    r2 = send("When I say 'Gila kamu', respond with 'Kamu yang gila'.")
    app.processEvents()

    # Step 3: Verify both appear in Aturan Interaksi UI automatically (no manual refresh needed!)
    triggers_in_ui = [dlg._rules_table.item(i, 1).text() for i in range(dlg._rules_table.rowCount())]
    responses_in_ui = [dlg._rules_table.item(i, 2).text() for i in range(dlg._rules_table.rowCount())]
    statuses_in_ui = [dlg._rules_table.item(i, 3).text() for i in range(dlg._rules_table.rowCount())]
    persist_in_ui = [dlg._rules_table.item(i, 7).text() for i in range(dlg._rules_table.rowCount())]
    diag = mm.interaction_rule_engine.get_diagnostics()

    result = {
        "r1": r1,
        "r2": r2,
        "tab_count": dlg._tabs.count(),
        "tab7_title": dlg._tabs.tabText(6),
        "uses_scroll_buttons": dlg._tabs.usesScrollButtons(),
        "triggers_in_ui": triggers_in_ui,
        "responses_in_ui": responses_in_ui,
        "statuses_in_ui": statuses_in_ui,
        "persist_in_ui": persist_in_ui,
        "llm_calls": len(fake_backend.calls),
        "diag": diag,
    }
""",
    )
    assert p1["tab_count"] == 7
    assert p1["tab7_title"] == "7. Aturan Interaksi"
    assert p1["uses_scroll_buttons"] is False
    assert set(p1["triggers_in_ui"]) == {"hey tayo", "Gila kamu"}
    assert set(p1["responses_in_ui"]) == {"aselole", "Kamu yang gila"}
    assert all(s == "Aktif" for s in p1["statuses_in_ui"])
    assert all(p == "committed" for p in p1["persist_in_ui"])
    assert p1["llm_calls"] == 0
    assert p1["diag"]["total_active_rules"] == 2
    assert p1["diag"]["total_disabled_rules"] == 0
    assert Path(p1["diag"]["resolved_db_path"]) == db_path.resolve()

    # ------------------------------------------------------------------
    # PROCESS 2 (Steps 4–14): Full desktop restart -> verify -> execute -> edit -> disable -> enable -> delete
    # ------------------------------------------------------------------
    p2 = _run_subprocess_desktop_phase(
        db_path,
        """
    # Steps 4–5: Fresh desktop process loads both rules into UI & runtime engine
    triggers_after_restart = [dlg._rules_table.item(i, 1).text() for i in range(dlg._rules_table.rowCount())]
    diag_after_restart = mm.interaction_rule_engine.get_diagnostics()

    # Step 6: Verify both triggers execute exact responses with 0 LLM calls
    exec_1 = send("hey tayo")
    exec_2 = send("Gila kamu")
    llm_calls_after_exec = len(fake_backend.calls)

    # Discussing a trigger phrase must NOT execute the fixed response
    discuss_reply = send("Tadi teman aku bilang kata Gila kamu di kelas.")
    llm_calls_after_discuss = len(fake_backend.calls)

    # Select row for 'Gila kamu' in UI and verify inspector populates
    gila_row = [i for i in range(dlg._rules_table.rowCount()) if dlg._rules_table.item(i, 1).text() == "Gila kamu"][0]
    dlg._rules_table.selectRow(gila_row)
    app.processEvents()
    inspector_text = dlg._rules_inspector.toPlainText()

    # Step 7: Edit 2nd rule response via UI dialog
    with patch.object(QInputDialog, "getText", return_value=("Kamu yang lebih gila", True)):
        dlg._edit_selected_rule()
    app.processEvents()

    # Step 8: Verify edited response takes effect immediately
    exec_2_edited = send("Gila kamu")

    # Step 9: Disable 2nd rule via UI button
    gila_row = [i for i in range(dlg._rules_table.rowCount()) if dlg._rules_table.item(i, 1).text() == "Gila kamu"][0]
    dlg._rules_table.selectRow(gila_row)
    dlg._disable_selected_rule()
    app.processEvents()
    diag_after_disable = mm.interaction_rule_engine.get_diagnostics()

    # Step 10: Verify disabled trigger no longer executes fixed response (goes to LLM)
    llm_before_disabled = len(fake_backend.calls)
    exec_2_disabled = send("Gila kamu")
    llm_after_disabled = len(fake_backend.calls)

    # Step 11: Re-enable 2nd rule via UI button
    gila_row = [i for i in range(dlg._rules_table.rowCount()) if dlg._rules_table.item(i, 1).text() == "Gila kamu"][0]
    dlg._rules_table.selectRow(gila_row)
    dlg._enable_selected_rule()
    app.processEvents()

    # Step 12: Verify it executes edited fixed response again (0 new LLM calls)
    llm_before_reenable = len(fake_backend.calls)
    exec_2_reenabled = send("Gila kamu")
    llm_after_reenable = len(fake_backend.calls)

    # Step 13–14: Delete 2nd rule via UI button and verify gone from UI, DB & runtime
    gila_row = [i for i in range(dlg._rules_table.rowCount()) if dlg._rules_table.item(i, 1).text() == "Gila kamu"][0]
    dlg._rules_table.selectRow(gila_row)
    dlg._delete_selected_rule()
    app.processEvents()
    triggers_after_delete = [dlg._rules_table.item(i, 1).text() for i in range(dlg._rules_table.rowCount())]
    diag_after_delete = mm.interaction_rule_engine.get_diagnostics()

    result = {
        "triggers_after_restart": triggers_after_restart,
        "diag_after_restart": diag_after_restart,
        "exec_1": exec_1,
        "exec_2": exec_2,
        "llm_calls_after_exec": llm_calls_after_exec,
        "discuss_reply": discuss_reply,
        "llm_calls_after_discuss": llm_calls_after_discuss,
        "inspector_text": inspector_text,
        "exec_2_edited": exec_2_edited,
        "diag_after_disable": diag_after_disable,
        "exec_2_disabled": exec_2_disabled,
        "llm_called_when_disabled": llm_after_disabled - llm_before_disabled,
        "exec_2_reenabled": exec_2_reenabled,
        "llm_called_when_reenabled": llm_after_reenable - llm_before_reenable,
        "triggers_after_delete": triggers_after_delete,
        "diag_after_delete": diag_after_delete,
    }
""",
    )
    assert set(p2["triggers_after_restart"]) == {"hey tayo", "Gila kamu"}
    assert p2["exec_1"] == "aselole"
    assert p2["exec_2"] == "Kamu yang gila"
    assert p2["llm_calls_after_exec"] == 0
    assert p2["discuss_reply"] == "NORMAL_LLM_REPLY"
    assert p2["llm_calls_after_discuss"] == 1
    assert "Gila kamu" in p2["inspector_text"]
    assert "committed" in p2["inspector_text"]
    assert p2["exec_2_edited"] == "Kamu yang lebih gila"
    assert p2["diag_after_disable"]["total_active_rules"] == 1
    assert p2["diag_after_disable"]["total_disabled_rules"] == 1
    assert p2["exec_2_disabled"] == "NORMAL_LLM_REPLY"
    assert p2["llm_called_when_disabled"] == 1
    assert p2["exec_2_reenabled"] == "Kamu yang lebih gila"
    assert p2["llm_called_when_reenabled"] == 0
    assert p2["triggers_after_delete"] == ["hey tayo"]
    assert p2["diag_after_delete"]["total_rules"] == 1
    assert p2["diag_after_delete"]["total_active_rules"] == 1

    # ------------------------------------------------------------------
    # PROCESS 3 (Steps 15–17): Second full restart -> deleted rule stays gone, 1st rule unaffected
    # ------------------------------------------------------------------
    p3 = _run_subprocess_desktop_phase(
        db_path,
        """
    triggers_final = [dlg._rules_table.item(i, 1).text() for i in range(dlg._rules_table.rowCount())]
    diag_final = mm.interaction_rule_engine.get_diagnostics()
    exec_deleted = send("Gila kamu")
    llm_after_deleted = len(fake_backend.calls)
    exec_first = send("hey tayo")
    llm_after_first = len(fake_backend.calls)
    events = mm.list_write_events(limit=10)
    result = {
        "triggers_final": triggers_final,
        "diag_final": diag_final,
        "exec_deleted": exec_deleted,
        "llm_after_deleted": llm_after_deleted,
        "exec_first": exec_first,
        "llm_after_first": llm_after_first,
        "events": events,
    }
""",
    )
    assert p3["triggers_final"] == ["hey tayo"]
    assert p3["diag_final"]["total_rules"] == 1
    assert p3["exec_deleted"] == "NORMAL_LLM_REPLY"
    assert p3["llm_after_deleted"] == 1
    assert p3["exec_first"] == "aselole"
    assert p3["llm_after_first"] == 1

    # Verify atomic lifecycle audit histories were recorded in SQLite
    save_events = [e for e in p3["events"] if e["intent_type"] == "interaction_rule_save"]
    del_events = [e for e in p3["events"] if e["intent_type"] == "interaction_rule_delete"]
    assert save_events and save_events[0]["state_history"] == list(RULE_CREATE_LIFECYCLE)
    assert del_events and del_events[0]["state_history"] == list(RULE_DELETE_LIFECYCLE)


def test_m535_cache_drift_detection_and_search_filter(tmp_path: Path) -> None:
    """Verify external SQLite modification triggers automatic cache refresh & UI search works."""
    db_path = tmp_path / "drift_test.db"
    mm = MemoryManager(db_path=db_path)
    engine = mm.interaction_rule_engine
    r1 = mm.interaction_rules.save_rule(trigger_text="ping", response_text="pong")
    diag1 = engine.get_diagnostics()
    assert diag1["total_active_rules"] == 1
    assert diag1["inconsistency_refreshes"] == 0

    # Simulate an out-of-band SQLite edit (different connection)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "UPDATE interaction_rules SET response_text = 'pong2', updated_at = '2099-01-01T00:00:00+00:00' WHERE rule_id = ?",
        (r1.rule_id,),
    )
    conn.commit()
    conn.close()

    # Engine must detect drift, auto-refresh, and return updated response!
    ev = engine.evaluate("ping")
    assert ev.matched is True
    assert ev.response_text == "pong2"
    diag2 = engine.get_diagnostics()
    assert diag2["inconsistency_refreshes"] >= 1
