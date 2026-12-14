"""Regression & real desktop-restart tests for M5.3.4 Patch:
Persistent Deterministic Interaction Rules & Contextual Response Proportionality.

Uses isolated temporary SQLite databases. Never touches production ``data/cassandra.db``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from continual_learning.memory.interaction_rules import (
    extract_interaction_rule_command,
    extract_interaction_rule_delete_command,
)
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    MemoryManager,
    MemoryPolicyRejectedError,
)
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.conversation_depth import ConversationDepthController, ConversationLevel
from core.conversation_policy import build_response_relevance_guidance
from core.inference import InferenceEngine
from core.model_loader import ModelLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FailIfCalledLlamaBackend:
    """Mock backend that fails the test if the LLM is invoked for a deterministic rule."""

    active_model_id = "qwen35-2b-q4-k-m"
    dtype_name = "Q4_K_M"
    device = "cuda:0"
    runtime_version = "mock-llama"
    model_sha256 = "mock-sha"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def unload(self) -> None:
        return None

    def _memory_probe(self) -> Any:
        from core.model_loader import MemorySnapshot

        return MemorySnapshot(
            ram_used_mb=4096.0,
            ram_available_mb=4096.0,
            ram_total_mb=12288.0,
            vram_allocated_mb=1400.0,
            vram_peak_allocated_mb=1400.0,
            vram_reserved_mb=1500.0,
            vram_free_mb=4500.0,
            vram_total_mb=6144.0,
        )

    def generate_chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        raise AssertionError("LLM must NOT be called when a deterministic fixed_response rule matches!")


class _RecordingLlamaBackend:
    """Mock backend that records prompt payloads for non-rule messages."""

    active_model_id = "qwen35-2b-q4-k-m"
    dtype_name = "Q4_K_M"
    device = "cuda:0"
    runtime_version = "mock-llama"
    model_sha256 = "mock-sha"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self, reply: str = "Oke, itu cuma kalimat biasa.") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def _memory_probe(self) -> Any:
        from core.model_loader import MemorySnapshot

        return MemorySnapshot(
            ram_used_mb=4096.0,
            ram_available_mb=4096.0,
            ram_total_mb=12288.0,
            vram_allocated_mb=1400.0,
            vram_peak_allocated_mb=1400.0,
            vram_reserved_mb=1500.0,
            vram_free_mb=4500.0,
            vram_total_mb=6144.0,
        )

    def generate(self, request: Any, **_kwargs: Any) -> Any:
        from types import SimpleNamespace

        self.calls.append(request)
        return SimpleNamespace(
            text=self.reply,
            content=self.reply,
            prompt_tokens=30,
            generated_tokens=8,
            latency_ms=12.0,
            tokens_per_second=50.0,
            peak_vram_mb=1400.0,
            device=self.device,
            dtype=self.dtype_name,
            thinking_disabled=True,
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
            tool_calls=(),
            finish_reason="stop",
        )


def _make_engine(db_path: Path, llama_backend: Any) -> tuple[InferenceEngine, MemoryManager]:
    mgr = MemoryManager(db_path=db_path)
    ret = MemoryRetriever(mgr)
    loader = ModelLoader(model_id="qwen35-2b-q4-k-m", project_root=PROJECT_ROOT)
    engine = InferenceEngine(
        model_loader=loader,
        llama_backend=llama_backend,
        memory_retriever=ret,
        active_backend_name="llama.cpp",
    )
    return engine, mgr


class TestPersistentInteractionRules:
    def test_exact_case_and_punctuation_matching_bypasses_llm(self, tmp_path: Path) -> None:
        db_path = tmp_path / "rules_exact.db"
        fail_llama = _FailIfCalledLlamaBackend()
        engine, mgr = _make_engine(db_path, fail_llama)
        assert mgr.get_memory_schema_version() == CURRENT_MEMORY_SCHEMA_VERSION

        # Store rule dynamically via natural Indonesian command (not hardcoded!)
        create_res = engine.generate_reply("Kalau aku bilang 'hey tayo', jawab 'aselole'", history=[])
        assert create_res.used_model is False
        assert create_res.resolution_source == "interaction_rule_saved"
        assert len(fail_llama.calls) == 0

        # Exact match, mixed case, and trailing punctuation MUST return exact "aselole" with 0 LLM calls
        for trigger_variant in ("hey tayo", "HEy TaYo", "hey tayo!", "  Hey   Tayo?! "):
            res = engine.generate_reply(trigger_variant, history=[])
            assert res.response_text == "aselole"
            assert res.used_model is False
            assert res.generated_tokens == 0
            assert res.resolution_source == "interaction_rule"
            assert len(fail_llama.calls) == 0

    def test_punctuation_normalization_can_be_disabled_per_rule(self, tmp_path: Path) -> None:
        db_path = tmp_path / "rules_nopunct.db"
        mgr = MemoryManager(db_path=db_path)
        mgr.interaction_rules.save_rule(
            trigger_text="hey tayo",
            response_text="aselole",
            normalize_punctuation=False,
        )
        assert mgr.interaction_rules.match_message("hey tayo") is not None
        assert mgr.interaction_rules.match_message("HEy TaYo") is not None
        assert mgr.interaction_rules.match_message("hey tayo!") is None

    def test_discussing_phrase_without_invoking_does_not_trigger_rule(self, tmp_path: Path) -> None:
        db_path = tmp_path / "rules_discuss.db"
        rec_llama = _RecordingLlamaBackend(reply="Itu cuma candaan ringan aja.")
        engine, mgr = _make_engine(db_path, rec_llama)
        mgr.interaction_rules.save_rule(trigger_text="hey tayo", response_text="aselole")

        for discussion in (
            "Kenapa tadi aku bilang hey tayo ya?",
            "Apa arti frase hey tayo dalam percakapan kita?",
            "Jangan bahas hey tayo dulu, aku mau tanya soal Python.",
        ):
            assert mgr.interaction_rules.match_message(discussion) is None
            res = engine.generate_reply(discussion, history=[])
            assert res.resolution_source != "interaction_rule"
            assert res.response_text != "aselole"

    def test_rule_deletion_and_policy_safety(self, tmp_path: Path) -> None:
        db_path = tmp_path / "rules_del.db"
        fail_llama = _FailIfCalledLlamaBackend()
        engine, mgr = _make_engine(db_path, fail_llama)
        mgr.interaction_rules.save_rule(trigger_text="hey tayo", response_text="aselole")

        # Policy rejects credentials inside interaction rules
        with pytest.raises(MemoryPolicyRejectedError):
            mgr.interaction_rules.save_rule(
                trigger_text="kode rahasia",
                response_text="password akunku adalah Rahasia999",
            )

        # Explicit delete command removes rule
        del_res = engine.generate_reply("Hapus aturan 'hey tayo'", history=[])
        assert del_res.resolution_source == "interaction_rule_deleted"
        assert mgr.interaction_rules.match_message("hey tayo") is None

    def test_real_two_process_desktop_restart_executes_sqlite_rule(self, tmp_path: Path) -> None:
        """Real 2-process PySide6 desktop GUI restart test (Process 1 saves -> Process 2 executes)."""
        db_path = tmp_path / "desktop_restart_rules.db"

        worker_code = r"""
import json, os, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
root = Path(sys.argv[1])
db_path = Path(sys.argv[2])
phase = sys.argv[3]
sys.path.insert(0, str(root))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.inference import InferenceEngine, InferenceResult
from core.model_loader import ModelLoader
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel

class _NoLLMBackend:
    active_model_id = "qwen35-2b-q4-k-m"
    dtype_name = "Q4_K_M"
    device = "cuda:0"
    runtime_version = "mock"
    model_sha256 = "sha"
    adapter_sha256 = None
    is_loaded = True
    def unload(self):
        return None
    def generate_chat(self, *a, **k):
        raise AssertionError("LLM should never be called for deterministic fixed_response rule!")

app = QApplication.instance() or QApplication([])
mgr = MemoryManager(db_path=db_path)
ret = MemoryRetriever(mgr)
loader = ModelLoader(model_id="qwen35-2b-q4-k-m", project_root=root)
engine = InferenceEngine(
    model_loader=loader,
    llama_backend=_NoLLMBackend(),
    memory_retriever=ret,
    active_backend_name="llama.cpp",
)
panel = ChatPanel()
panel.set_startup_ready(True)
ctrl = ChatSessionController(chat_panel=panel, engine=engine)

def run_turn(msg):
    loop = QEventLoop()
    out = []
    def done(r):
        out.append(r)
        loop.quit()
    def fail(e):
        out.append(RuntimeError(e))
        loop.quit()
    ctrl.turn_completed.connect(done)
    ctrl.turn_failed.connect(fail)
    QTimer.singleShot(20, lambda: panel.submit_text(msg))
    loop.exec()
    ctrl.turn_completed.disconnect(done)
    ctrl.turn_failed.disconnect(fail)
    if isinstance(out[0], Exception):
        raise out[0]
    return out[0]

try:
    if phase == "save":
        r = run_turn("Kalau aku bilang 'hey tayo', jawab 'aselole'")
        print(json.dumps({"pid": os.getpid(), "reply": r.response_text, "used_model": r.used_model, "source": r.resolution_source}))
    else:
        r1 = run_turn("hey tayo")
        r2 = run_turn("HEy TaYo")
        r3 = run_turn("hey tayo!")
        print(json.dumps({
            "pid": os.getpid(),
            "replies": [r1.response_text, r2.response_text, r3.response_text],
            "used_model": [r1.used_model, r2.used_model, r3.used_model],
            "sources": [r1.resolution_source, r2.resolution_source, r3.resolution_source],
        }))
finally:
    ctrl.shutdown()
    app.processEvents()
"""
        p1 = subprocess.run(
            [sys.executable, "-c", worker_code, str(PROJECT_ROOT), str(db_path), "save"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert p1.returncode == 0, f"Process 1 failed: {p1.stderr}"
        out1 = json.loads(p1.stdout.strip().splitlines()[-1])
        assert out1["used_model"] is False
        assert out1["source"] == "interaction_rule_saved"

        p2 = subprocess.run(
            [sys.executable, "-c", worker_code, str(PROJECT_ROOT), str(db_path), "exec"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert p2.returncode == 0, f"Process 2 failed: {p2.stderr}"
        out2 = json.loads(p2.stdout.strip().splitlines()[-1])
        assert out2["pid"] != out1["pid"]
        assert out2["replies"] == ["aselole", "aselole", "aselole"]
        assert out2["used_model"] == [False, False, False]
        assert out2["sources"] == ["interaction_rule", "interaction_rule", "interaction_rule"]


class TestContextualResponseProportionality:
    def test_proportionality_guidance_adapts_by_intent(self) -> None:
        ctrl = ConversationDepthController()

        # Simple greeting -> very_short, no paragraphs, no generic closing
        s_greet = ctrl.decide("Hai Cassandra", history=[])
        g_greet = build_response_relevance_guidance(
            conversation_level=s_greet.conversation_level.value,
            response_length=s_greet.response_length.value,
            interaction_style=s_greet.interaction_style.value,
            max_questions=s_greet.max_questions,
        )
        assert s_greet.conversation_level == ConversationLevel.CASUAL
        assert "1–2 kalimat" in g_greet
        assert "penutup generik" in g_greet

        # Casual joke -> casual/short, no counseling tone
        s_joke = ctrl.decide("Haha kocak banget sih hari ini", history=[])
        g_joke = build_response_relevance_guidance(
            conversation_level=s_joke.conversation_level.value,
            response_length=s_joke.response_length.value,
            interaction_style=s_joke.interaction_style.value,
            max_questions=s_joke.max_questions,
        )
        assert s_joke.conversation_level == ConversationLevel.CASUAL
        assert "RINGAN/LANGSUNG" in g_joke

        # Technical question -> retains structured technical explanation
        g_tech = build_response_relevance_guidance(
            conversation_level="level_1_conversational",
            response_length="structured",
            interaction_style="structured_technical",
            max_questions=0,
        )
        assert "TEKNIS" in g_tech
        assert "cukup detail" in g_tech

        # Deep talk -> retains appropriate reflective depth
        s_deep = ctrl.decide(
            "Aku pengen deep talk tentang arah hidup dan keraguanku akhir-akhir ini",
            history=[],
        )
        g_deep = build_response_relevance_guidance(
            conversation_level=s_deep.conversation_level.value,
            response_length=s_deep.response_length.value,
            interaction_style=s_deep.interaction_style.value,
            max_questions=s_deep.max_questions,
        )
        assert s_deep.conversation_level == ConversationLevel.DEEP_TALK
        assert "DEEP TALK" in g_deep

    def test_rule_command_parsers(self) -> None:
        assert extract_interaction_rule_command("Kalau aku bilang 'hey tayo', jawab 'aselole'") == (
            "hey tayo",
            "aselole",
        )
        assert extract_interaction_rule_command(
            "Whenever I send the prompt 'Narutooo', you must respond 'Saskeeeh'. Save this instruction for the next session."
        ) == ("Narutooo", "Saskeeeh")
        assert extract_interaction_rule_command(
            'Aku mau ngeetest memoryu nih, tiap aku kirim prompt "Narutooo" kamu wajib jawab "Saskeeeh", aku bakal ngetest di sesi selanjutnya jadi simpan di memori yah'
        ) == ("Narutooo", "Saskeeeh")
        assert extract_interaction_rule_command(
            "Misalnya kalau aku bilang 'tes', jawab 'oke'"
        ) is None
        assert extract_interaction_rule_delete_command("Hapus aturan 'hey tayo'") == "hey tayo"


class TestSection10RealDesktopRestartAndLifecycle:
    def test_real_two_process_desktop_narutooo_saskeeeh_and_tab7_ui(self, tmp_path: Path) -> None:
        """Section 10 mandatory real 2-process PySide6 desktop restart test + Tab 7 UI + trigger_count."""
        db_path = tmp_path / "m534_narutooo_desktop.db"

        worker_code = r"""
import json, os, sys
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
root = Path(sys.argv[1])
db_path = Path(sys.argv[2])
phase = sys.argv[3]
sys.path.insert(0, str(root))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.inference import InferenceEngine
from core.model_loader import ModelLoader
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.memory_dialog import MemoryManagementDialog

class _NoLLMBackend:
    active_model_id = "qwen35-2b-q4-k-m"
    dtype_name = "Q4_K_M"
    device = "cuda:0"
    runtime_version = "mock"
    model_sha256 = "sha"
    adapter_sha256 = None
    is_loaded = True
    def unload(self): return None
    def generate(self, *a, **k):
        raise AssertionError("Qwen LLM must be bypassed for deterministic fixed_response rule!")

app = QApplication.instance() or QApplication([])
mgr = MemoryManager(db_path=db_path)
ret = MemoryRetriever(mgr)
ext = MemoryExtractor(mgr)
loader = ModelLoader(model_id="qwen35-2b-q4-k-m", project_root=root)
engine = InferenceEngine(
    model_loader=loader,
    llama_backend=_NoLLMBackend(),
    memory_retriever=ret,
    active_backend_name="llama.cpp",
)
panel = ChatPanel()
panel.set_startup_ready(True)
ctrl = ChatSessionController(chat_panel=panel, engine=engine, memory_extractor=ext)

def run_turn(msg):
    loop = QEventLoop()
    out = []
    def done(r):
        out.append(r)
        loop.quit()
    def fail(e):
        out.append(RuntimeError(e))
        loop.quit()
    ctrl.turn_completed.connect(done)
    ctrl.turn_failed.connect(fail)
    QTimer.singleShot(20, lambda: panel.submit_text(msg))
    loop.exec()
    ctrl.turn_completed.disconnect(done)
    ctrl.turn_failed.disconnect(fail)
    if isinstance(out[0], Exception):
        raise out[0]
    return out[0]

try:
    if phase == "A":
        r = run_turn(
            "Whenever I send the prompt 'Narutooo', you must respond 'Saskeeeh'. Save this instruction for the next session."
        )
        dlg = MemoryManagementDialog(mgr)
        tab_count = dlg._tabs.count()
        tab7_title = dlg._tabs.tabText(6)
        ui_rows = dlg._rules_table.rowCount()
        ui_type = dlg._rules_table.item(0, 0).text() if ui_rows else None
        ui_trig = dlg._rules_table.item(0, 1).text() if ui_rows else None
        ui_resp = dlg._rules_table.item(0, 2).text() if ui_rows else None
        dlg.close()
        print(json.dumps({
            "pid": os.getpid(),
            "source": r.resolution_source,
            "episodes_count": len(mgr.longitudinal.list_episodes(status="active")),
            "write_events_count": len(mgr.list_write_events(limit=10)),
            "tab_count": tab_count,
            "tab7_title": tab7_title,
            "ui_rows": ui_rows,
            "ui_type": ui_type,
            "ui_trig": ui_trig,
            "ui_resp": ui_resp,
        }))
    else:
        r1 = run_turn("Narutooo")
        r2 = run_turn("narutooo")
        r3 = run_turn("Narutooo!")
        rules = mgr.interaction_rules.list_rules()
        print(json.dumps({
            "pid": os.getpid(),
            "replies": [r1.response_text, r2.response_text, r3.response_text],
            "used_model": [r1.used_model, r2.used_model, r3.used_model],
            "trigger_count": rules[0].trigger_count if rules else 0,
            "last_triggered_at": rules[0].last_triggered_at if rules else None,
        }))
finally:
    ctrl.shutdown()
    app.processEvents()
"""
        p_a = subprocess.run(
            [sys.executable, "-c", worker_code, str(PROJECT_ROOT), str(db_path), "A"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert p_a.returncode == 0, f"Session A failed: {p_a.stderr}"
        out_a = json.loads(p_a.stdout.strip().splitlines()[-1])
        assert out_a["source"] == "interaction_rule_saved"
        assert out_a["episodes_count"] == 0  # NOT misclassified as personal_story!
        assert out_a["write_events_count"] == 1  # NO duplicate save events!
        assert out_a["tab_count"] == 7
        assert out_a["tab7_title"] == "7. Aturan Interaksi"
        assert out_a["ui_rows"] == 1
        assert out_a["ui_type"] == "phrase_response"
        assert out_a["ui_trig"] == "Narutooo"
        assert out_a["ui_resp"] == "Saskeeeh"

        p_b = subprocess.run(
            [sys.executable, "-c", worker_code, str(PROJECT_ROOT), str(db_path), "B"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert p_b.returncode == 0, f"Session B failed: {p_b.stderr}"
        out_b = json.loads(p_b.stdout.strip().splitlines()[-1])
        assert out_b["pid"] != out_a["pid"]
        assert out_b["replies"] == ["Saskeeeh", "Saskeeeh", "Saskeeeh"]
        assert out_b["used_model"] == [False, False, False]
        assert out_b["trigger_count"] == 3
        assert out_b["last_triggered_at"] is not None

    def test_multiple_rules_disable_edit_delete_and_recovery(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m534_multi_rules.db"
        mgr = MemoryManager(db_path=db_path)
        store = mgr.interaction_rules

        r1 = store.save_rule(trigger_text="ping", response_text="pong")
        r2 = store.save_rule(trigger_text="halo kapten", response_text="siap laksanakan")
        assert store.match_message("ping").response_text == "pong"
        assert store.match_message("halo kapten").response_text == "siap laksanakan"

        # Disable r1 -> no longer matches
        store.set_rule_enabled(r1.rule_id, False)
        assert store.match_message("ping") is None

        # Edit r2 -> new response active immediately
        store.update_rule(r2.rule_id, response_text="siap 86")
        assert store.match_message("halo kapten").response_text == "siap 86"

        # Delete r2 -> no longer matches
        store.delete_rule(r2.rule_id)
        assert store.match_message("halo kapten") is None

        # Recovery of a misclassified personal_story episode preserves history as archived
        ep, _ = mgr.longitudinal.record_episode(
            topic="personal_story",
            summary='Tiap pengguna kirim prompt "Alpha" kamu wajib jawab "Omega", simpan di memori ya',
            extraction_provenance="explicit_user_save",
        )
        recovered = store.recover_misclassified_rule_episodes()
        assert len(recovered) == 1
        assert recovered[0].trigger_text == "Alpha"
        assert recovered[0].response_text == "Omega"
        # Original episode preserved as archived (not deleted!)
        archived = mgr.longitudinal.list_episodes(status="archived")
        assert any(e.episode_id == ep.episode_id for e in archived)
