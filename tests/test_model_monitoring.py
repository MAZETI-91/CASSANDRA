"""Automated tests for Milestone 4 — Model Registry, Monitoring, Switching & GUI.

Uses mocked inference/torch objects so tests run fast with zero GPU VRAM usage.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.dataset_builder import DatasetBuilder
from continual_learning.experience_store import ExperienceStore, FeedbackType
from continual_learning.feedback_collector import FeedbackCollector
from core.inference import InferenceEngine, InferenceError, InferenceOOMError
from core.model_loader import (
    AdapterLoadError,
    MemorySnapshot,
    ModelLoader,
    ModelState,
)
from core.model_monitor import ModelMonitor, TimeFilter
from core.model_registry import ModelRegistry, compute_adapter_sha256
from desktop.main import (
    ChatSessionController,
    FeedbackUIController,
    load_app_config,
)
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.monitoring_dialog import ModelMonitoringDialog


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


class _FakeTensor:
    def __init__(self, tokens: list[int]) -> None:
        self._tokens = tokens
        self.shape = (1, len(tokens))

    def to(self, _device: str) -> "_FakeTensor":
        return self

    def __getitem__(self, idx: int) -> list[int]:
        assert idx == 0
        return self._tokens


class _FakeCuda:
    def __init__(
        self,
        available: bool = True,
        free_mb: float = 4800.0,
    ) -> None:
        self._available = available
        self._free_bytes = int(free_mb * 1024 * 1024)
        self.allocated_bytes = 0
        self.peak_bytes = 0
        self.empty_cache_calls = 0

    def is_available(self) -> bool:
        return self._available

    def get_device_name(self, _idx: int = 0) -> str:
        return "Mock RTX 3050 6GB"

    def mem_get_info(self, _idx: int = 0) -> tuple[int, int]:
        total = 6144 * 1024 * 1024
        return (max(0, self._free_bytes - self.allocated_bytes), total)

    def memory_allocated(self) -> int:
        return self.allocated_bytes

    def memory_reserved(self) -> int:
        return self.allocated_bytes

    def max_memory_allocated(self) -> int:
        return self.peak_bytes

    def reset_peak_memory_stats(self) -> None:
        self.peak_bytes = self.allocated_bytes

    def is_bf16_supported(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1
        self.allocated_bytes = 0

    def ipc_collect(self) -> None:
        pass


class _FakeTorch:
    __version__ = "2.11.0+cu128"
    float16 = "float16"
    bfloat16 = "bfloat16"
    float32 = "float32"

    class version:
        cuda = "12.8"

    def __init__(self, cuda_available: bool = True, free_mb: float = 4800.0) -> None:
        self.cuda = _FakeCuda(available=cuda_available, free_mb=free_mb)

    def inference_mode(self) -> Any:
        return nullcontext()


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, reply_text: str) -> None:
        self._reply_text = reply_text

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return list(range(max(1, len(text.split()))))

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        _ = (return_tensors, add_special_tokens)
        return {"input_ids": _FakeTensor(self.encode(text))}

    def decode(self, _ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return self._reply_text


class _FakeModel:
    def __init__(
        self,
        fake_torch: _FakeTorch,
        *,
        fail_with: Optional[Exception] = None,
        tag: str = "base",
    ) -> None:
        self._torch = fake_torch
        self._fail_with = fail_with
        self.tag = tag

    def to(self, _device: str) -> "_FakeModel":
        self._torch.cuda.allocated_bytes = 1136 * 1024 * 1024
        self._torch.cuda.peak_bytes = 1280 * 1024 * 1024
        return self

    def eval(self) -> "_FakeModel":
        return self

    def generate(self, **kwargs: Any) -> _FakeTensor:
        if self._fail_with is not None:
            raise self._fail_with
        self._torch.cuda.peak_bytes = 1280 * 1024 * 1024
        prompt_ids = kwargs["input_ids"][0]
        return _FakeTensor(prompt_ids + [11, 12, 13, 14, 15])


def _wait_for(cond: Any, qapp: QApplication, timeout_ms: int = 3000) -> bool:
    deadline = time.perf_counter() + (timeout_ms / 1000.0)
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


# 1. Inference success generates metadata log & 3. Privacy mode never stores raw text
def test_inference_success_logs_metadata_only_and_never_stores_raw_content(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cassandra.db"
    fake_torch = _FakeTorch(cuda_available=True)
    secret_prompt = "RAHASIA_JURNAL_PRIBADI_12345 aku hari ini sedih sekali"
    secret_reply = "RAHASIA_BALASAN_98765 terima kasih sudah bercerita."

    loader = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="base-qwen3-0.6b",
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: _FakeTokenizer(secret_reply),
        model_loader_fn=lambda *a, **k: _FakeModel(fake_torch),
    )
    monitor = ModelMonitor(
        db_path=db_path,
        privacy_mode=True,
        default_export_dir=tmp_path / "monitoring",
    )
    engine = InferenceEngine(model_loader=loader, monitor=monitor)

    result = engine.generate_reply(secret_prompt)
    assert result.request_id
    assert result.model_id == "base-qwen3-0.6b"

    logs = monitor.list_inference_logs()
    assert len(logs) == 1
    log = logs[0]
    assert log.request_id == result.request_id
    assert log.model_id == "base-qwen3-0.6b"
    assert log.inference_status == "success"
    assert log.input_tokens > 0
    assert log.output_tokens == 5
    assert log.peak_vram_mb == 1280.0
    assert log.error_type is None

    # Verify raw prompt/response do NOT exist anywhere in inference_logs or exports
    conn = sqlite3.connect(str(db_path))
    row_dump = str(conn.execute("SELECT * FROM inference_logs").fetchall())
    conn.close()
    assert secret_prompt not in row_dump
    assert secret_reply not in row_dump

    csv_path = monitor.export_inference_metrics_csv()
    csv_text = csv_path.read_text(encoding="utf-8")
    assert secret_prompt not in csv_text
    assert secret_reply not in csv_text
    assert result.request_id in csv_text


# 2. Failed inference still logs error metadata without breaking error propagation
def test_failed_inference_records_error_log(tmp_path: Path) -> None:
    db_path = tmp_path / "cassandra.db"
    fake_torch = _FakeTorch(cuda_available=True)

    loader_oom = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="m2a-naive-lora",
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("unused"),
        model_loader_fn=lambda *a, **k: _FakeModel(
            fake_torch, fail_with=RuntimeError("CUDA out of memory")
        ),
    )
    monitor = ModelMonitor(db_path=db_path, privacy_mode=True)
    engine = InferenceEngine(model_loader=loader_oom, monitor=monitor)

    with pytest.raises(InferenceOOMError):
        engine.generate_reply("Coba tes kegagalan OOM.")

    logs = monitor.list_inference_logs()
    assert len(logs) == 1
    assert logs[0].inference_status == "error"
    assert logs[0].error_type == "InferenceOOMError"
    assert logs[0].model_id == "m2a-naive-lora"

    # Generic generation failure also logged
    loader_gen_err = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="base-qwen3-0.6b",
        hf_cache_dir=str(tmp_path / "hf2"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("unused"),
        model_loader_fn=lambda *a, **k: _FakeModel(
            fake_torch, fail_with=ValueError("invalid logits")
        ),
    )
    engine2 = InferenceEngine(model_loader=loader_gen_err, monitor=monitor)
    with pytest.raises(InferenceError):
        engine2.generate_reply("Coba tes error generasi.")

    logs_after = monitor.list_inference_logs()
    assert len(logs_after) == 2
    assert logs_after[0].inference_status == "error"
    assert logs_after[0].error_type == "ValueError"


# 4. Feedback links to exact request_id and model_id (end-to-end GUI + SQLite)
def test_explicit_feedback_linked_to_exact_request_id_and_model_id(
    tmp_path: Path, qapp: QApplication
) -> None:
    db_path = tmp_path / "cassandra.db"
    fake_torch = _FakeTorch(cuda_available=True)

    store = ExperienceStore(db_path=db_path)
    registry = ModelRegistry(db_path=db_path)
    registry.register_model(
        model_id="m2a-naive-lora",
        display_name="M2-A Naive LoRA",
        base_model="Qwen/Qwen3-0.6B",
        training_stage="naive_lora",
        set_active=True,
    )
    monitor = ModelMonitor(
        db_path=db_path,
        default_export_dir=tmp_path / "monitoring",
        registry=registry,
    )
    loader = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="m2a-naive-lora",
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: _FakeTokenizer(
            "Aku mendengarkan ceritamu dengan tenang."
        ),
        model_loader_fn=lambda *a, **k: _FakeModel(fake_torch),
    )
    engine = InferenceEngine(model_loader=loader, monitor=monitor)
    collector = FeedbackCollector(store=store, session_id="sess-m4-link")
    builder = DatasetBuilder(store=store, default_export_dir=tmp_path / "exports")

    panel = ChatPanel()
    session_ctrl = ChatSessionController(
        chat_panel=panel, engine=engine, registry=registry
    )
    _fb_ctrl = FeedbackUIController(
        chat_panel=panel, collector=collector, builder=builder
    )

    completed: list[Any] = []
    session_ctrl.turn_completed.connect(completed.append)

    panel.submit_text("Hari ini cukup padat dan melelahkan.")
    assert _wait_for(lambda: len(completed) == 1, qapp, timeout_ms=3000) is True
    inf_result = completed[0]

    # Before clicking feedback, SQLite feedback_records must STILL be empty
    assert store.list_feedback() == []

    turn_id = panel.assistant_turn_ids[0]
    panel.get_turn_feedback_buttons(turn_id)["helpful"].click()
    qapp.processEvents()

    saved = store.list_feedback()
    assert len(saved) == 1
    assert saved[0].feedback_type == FeedbackType.HELPFUL.value
    assert saved[0].request_id == inf_result.request_id
    assert saved[0].model_id == "m2a-naive-lora"

    # Feedback summary CSV export contains ONLY metadata counts, no raw chat text
    fb_csv = monitor.export_feedback_summary_csv()
    fb_csv_text = fb_csv.read_text(encoding="utf-8")
    assert "m2a-naive-lora" in fb_csv_text
    assert "padat dan melelahkan" not in fb_csv_text
    assert "mendengarkan ceritamu" not in fb_csv_text

    # Dashboard metrics reflect explicit positive feedback denominator (1/1)
    summary = monitor.get_dashboard_metrics(
        time_filter=TimeFilter.ALL_TIME,
        loader_state=loader.state.value,
        torch_module=fake_torch,
    )
    assert summary.positive_feedback_count == 1
    assert summary.negative_feedback_count == 0
    assert summary.total_explicit_feedback_count == 1
    assert summary.positive_feedback_pct == 100.0

    session_ctrl.shutdown(unload_model=True)
    panel.close()


def _synthetic_multi_adapter_config() -> dict[str, Any]:
    """Synthetic multi-adapter registry config used by M4 registry/switch unit tests."""
    return {
        "model": {"model_id": "Qwen/Qwen3-0.6B", "dtype": "float16"},
        "model_registry": {
            "default_active_model_id": "base-qwen3-0.6b",
            "fallback_model_id": "base-qwen3-0.6b",
            "min_free_ram_mb": 256,
            "min_free_vram_mb": 1400,
            "registered_models": [
                {
                    "model_id": "base-qwen3-0.6b",
                    "display_name": "Base Qwen3-0.6B",
                    "base_model": "Qwen/Qwen3-0.6B",
                    "runtime_backend": "transformers",
                    "adapter_path": None,
                    "training_stage": "base",
                    "status": "stable",
                },
                {
                    "model_id": "m1-bootstrap-lora",
                    "display_name": "M1 Bootstrap LoRA",
                    "base_model": "Qwen/Qwen3-0.6B",
                    "runtime_backend": "transformers",
                    "adapter_path": "models/adapters/m1_bootstrap",
                    "training_stage": "m1_bootstrap",
                    "parent_model_id": "base-qwen3-0.6b",
                    "status": "experimental",
                },
                {
                    "model_id": "m2a-naive-lora",
                    "display_name": "M2-A Naive LoRA",
                    "base_model": "Qwen/Qwen3-0.6B",
                    "runtime_backend": "transformers",
                    "adapter_path": "models/adapters/m2a_naive",
                    "training_stage": "m2a_naive",
                    "parent_model_id": "m1-bootstrap-lora",
                    "status": "experimental",
                },
                {
                    "model_id": "m2b-replay-lora",
                    "display_name": "M2-B Replay LoRA",
                    "base_model": "Qwen/Qwen3-0.6B",
                    "runtime_backend": "transformers",
                    "adapter_path": "models/adapters/m2b_replay",
                    "training_stage": "m2b_replay",
                    "parent_model_id": "m1-bootstrap-lora",
                    "status": "experimental",
                },
            ],
        },
    }


# 5. Model registry registers multiple adapters + non-destructive v1 DB migration
def test_model_registry_registers_multiple_adapters_and_preserves_v1_db(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_v1.db"

    # Simulate an existing M3 v1 database with pre-existing feedback row
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-11-30T00:00:00+00:00')"
    )
    conn.execute(
        """
        CREATE TABLE feedback_records (
            feedback_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            session_id TEXT NOT NULL,
            user_message TEXT NOT NULL,
            assistant_response TEXT NOT NULL,
            feedback_type TEXT NOT NULL,
            preferred_response TEXT,
            rejected_response TEXT,
            preference_category TEXT NOT NULL DEFAULT 'general',
            explicit_training_consent INTEGER NOT NULL DEFAULT 0,
            training_approved INTEGER NOT NULL DEFAULT 0,
            exported_status TEXT NOT NULL DEFAULT 'not_exported',
            interaction_hash TEXT NOT NULL,
            submission_hash TEXT NOT NULL UNIQUE
        )
        """
    )
    conn.execute(
        """
        INSERT INTO feedback_records VALUES (
            'fb-legacy-1', '2026-11-30T01:00:00+00:00', 'sess-old',
            'Pesan lama', 'Balasan lama', 'helpful', 'Balasan lama', NULL,
            'general', 0, 0, 'not_exported', 'ih1', 'sh1'
        )
        """
    )
    conn.commit()
    conn.close()

    # Create mock local adapter folder to test deterministic adapter_sha256
    adapter_dir = tmp_path / "models" / "adapters" / "m2a_naive"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter-bytes")

    registry = ModelRegistry(db_path=db_path, project_root=tmp_path)
    cfg = _synthetic_multi_adapter_config()
    models = registry.sync_from_config(cfg)

    model_ids = {m.model_id for m in models}
    assert {
        "base-qwen3-0.6b",
        "m1-bootstrap-lora",
        "m2a-naive-lora",
        "m2b-replay-lora",
    }.issubset(model_ids)

    # Stable base remains active by default (M2-A is NOT auto-promoted)
    active = registry.get_active_model()
    assert active is not None
    assert active.model_id == "base-qwen3-0.6b"

    # M2-A adapter SHA-256 computed deterministically
    m2a = registry.get_model("m2a-naive-lora")
    assert m2a is not None
    assert m2a.adapter_sha256 == compute_adapter_sha256(
        "models/adapters/m2a_naive", project_root=tmp_path
    )
    assert m2a.adapter_sha256 is not None

    # Pre-existing v1 feedback row MUST be preserved intact!
    store = ExperienceStore(db_path=db_path)
    assert store.get_monitoring_schema_version() >= 2
    legacy = store.get_feedback("fb-legacy-1")
    assert legacy is not None
    assert legacy.user_message == "Pesan lama"
    assert legacy.request_id is None
    assert legacy.model_id is None

    # JSON export contains all models and no raw conversation text
    reg_json = registry.export_registry_json(tmp_path / "reg.json")
    parsed = json.loads(reg_json.read_text(encoding="utf-8"))
    assert parsed["model_count"] >= 4
    assert parsed["auto_uploaded"] is False
    assert parsed["contains_raw_conversations"] is False


# 6. Model switching prevents double loading and falls back safely on adapter failure
def test_model_switching_unloads_first_no_double_loading_and_fallback_on_failure(
    tmp_path: Path,
) -> None:
    fake_torch = _FakeTorch(cuda_available=True)
    events: list[str] = []
    resident_models = {"count": 0, "max_concurrent": 0}

    def fake_model_loader(*_a: Any, **_k: Any) -> _FakeModel:
        resident_models["count"] += 1
        resident_models["max_concurrent"] = max(
            resident_models["max_concurrent"], resident_models["count"]
        )
        events.append("load_base")
        return _FakeModel(fake_torch)

    def fake_adapter_loader(base_model: Any, adapter_path: str) -> Any:
        if "broken_adapter" in adapter_path:
            events.append("adapter_fail")
            raise RuntimeError("Corrupted adapter safetensors")
        events.append(f"attach:{Path(adapter_path).name}")
        return base_model

    loader = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="base-qwen3-0.6b",
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("ok"),
        model_loader_fn=fake_model_loader,
        adapter_loader_fn=fake_adapter_loader,
        project_root=tmp_path,
    )

    orig_empty_cache = fake_torch.cuda.empty_cache

    def tracked_empty_cache() -> None:
        if resident_models["count"] > 0:
            resident_models["count"] = 0
            events.append("empty_cache")
        orig_empty_cache()

    fake_torch.cuda.empty_cache = tracked_empty_cache  # type: ignore[method-assign]

    # Load initial base model
    loader.load()
    assert loader.is_loaded is True
    assert resident_models["count"] == 1

    # Switch to valid M2-A adapter -> must unload BEFORE loading new model
    res_ok = loader.switch_model(
        target_model_id="m2a-naive-lora",
        target_base_model="Qwen/Qwen3-0.6B",
        target_adapter_path="models/adapters/m2a_naive",
        target_adapter_sha256="abc123",
        load_now=True,
    )
    assert res_ok.success is True
    assert res_ok.active_model_id == "m2a-naive-lora"
    assert res_ok.fell_back is False
    assert resident_models["max_concurrent"] == 1  # NEVER 2 models loaded simultaneously!

    # Switch to broken adapter -> must NOT crash and MUST fall back to m2a-naive-lora
    res_fail = loader.switch_model(
        target_model_id="m2b-broken",
        target_base_model="Qwen/Qwen3-0.6B",
        target_adapter_path="models/adapters/broken_adapter",
        fallback_model_id="base-qwen3-0.6b",
        fallback_base_model="Qwen/Qwen3-0.6B",
        load_now=True,
    )
    assert res_fail.success is False
    assert res_fail.fell_back is True
    assert res_fail.active_model_id == "m2a-naive-lora"
    assert loader.is_loaded is True
    assert resident_models["max_concurrent"] == 1


# 7. Monitoring works cleanly when CUDA is unavailable & 8. Empty dashboard works
def test_monitoring_without_cuda_and_empty_dashboard_renders_cleanly(
    tmp_path: Path, qapp: QApplication
) -> None:
    db_path = tmp_path / "empty.db"
    no_cuda_torch = _FakeTorch(cuda_available=False)

    registry = ModelRegistry(db_path=db_path, project_root=tmp_path)
    registry.sync_from_config(load_app_config())
    monitor = ModelMonitor(
        db_path=db_path,
        privacy_mode=True,
        default_export_dir=tmp_path / "monitoring",
        registry=registry,
    )
    loader = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="base-qwen3-0.6b",
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=no_cuda_torch,
    )

    # Empty dashboard metrics when CUDA is unavailable
    summary = monitor.get_dashboard_metrics(
        time_filter=TimeFilter.LAST_24H,
        loader_state=loader.state.value,
        torch_module=no_cuda_torch,
    )
    assert summary.cuda_available is False
    assert summary.vram_total_mb is None
    assert summary.total_inferences == 0
    assert summary.positive_feedback_pct is None

    # Open Monitoring GUI dialog with empty history and test all 3 local exports
    dlg = ModelMonitoringDialog(
        monitor=monitor,
        registry=registry,
        model_loader=loader,
    )
    dlg.show()
    qapp.processEvents()
    assert dlg.isVisible()
    assert dlg.last_summary is not None
    assert dlg.last_summary.total_inferences == 0
    assert "0/0" in dlg._lbl_fb_pct.text()

    # Test time filters
    for idx in range(dlg._filter_combo.count()):
        dlg._filter_combo.setCurrentIndex(idx)
        qapp.processEvents()
        assert dlg.last_summary is not None

    # Test all 3 local metadata export buttons
    dlg._btn_export_inf.click()
    dlg._btn_export_reg.click()
    dlg._btn_export_fb.click()
    qapp.processEvents()

    exported_files = list((tmp_path / "monitoring").iterdir())
    names = [p.name for p in exported_files]
    assert any(n.startswith("inference_metrics_") and n.endswith(".csv") for n in names)
    assert any(n.startswith("model_registry_") and n.endswith(".json") for n in names)
    assert any(n.startswith("feedback_summary_") and n.endswith(".csv") for n in names)

    # Verify inference CSV header even when empty
    inf_csv = next(p for p in exported_files if p.name.startswith("inference_metrics_"))
    with inf_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        assert "request_id" in header
        assert "user_message" not in header
        assert "assistant_response" not in header

    dlg.close()


def test_background_qthread_switch_fallback_and_fail_safe_monitor_logging(
    tmp_path: Path, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "switch_gui.db"
    fake_torch = _FakeTorch(cuda_available=True)

    registry = ModelRegistry(db_path=db_path, project_root=tmp_path)
    cfg = _synthetic_multi_adapter_config()
    registry.sync_from_config(cfg)

    monitor = ModelMonitor(db_path=db_path, registry=registry)
    loader = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="base-qwen3-0.6b",
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=fake_torch,
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("Halo, aku siap mendengarkan."),
        model_loader_fn=lambda *a, **k: _FakeModel(fake_torch),
        project_root=tmp_path,
    )
    engine = InferenceEngine(model_loader=loader, monitor=monitor)

    # Simulate broken SQLite during monitoring log -> inference MUST still succeed!
    monkeypatch.setattr(
        monitor,
        "_transaction",
        lambda: (_ for _ in ()).throw(sqlite3.OperationalError("database locked")),
    )
    res = engine.generate_reply("Tes fail-safe monitoring.")
    assert res.response_text == "Halo, aku siap mendengarkan."
    monkeypatch.undo()

    # Background QThread switch to missing adapter (m2a-naive-lora folder doesn't exist)
    panel = ChatPanel()
    ctrl = ChatSessionController(
        chat_panel=panel,
        engine=engine,
        registry=registry,
        config=cfg,
    )
    switched_results: list[Any] = []
    ctrl.model_switched.connect(switched_results.append)

    ctrl.request_switch_model("m2a-naive-lora")
    assert _wait_for(lambda: len(switched_results) == 1, qapp, timeout_ms=3000) is True

    sw = switched_results[0]
    assert sw.success is False
    assert sw.fell_back is True
    assert sw.active_model_id == "base-qwen3-0.6b"
    assert panel.error_message is not None
    assert registry.get_active_model() is not None
    assert registry.get_active_model().model_id == "base-qwen3-0.6b"
    events = registry.list_switch_events()
    assert len(events) == 1
    assert events[0].status == "fallback"

    ctrl.shutdown(unload_model=True)
    panel.close()
