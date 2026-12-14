"""M5.4.1 Regression Tests — Qwen3.5-4B Production Promotion & Qwen3.5-2B Removal.

Verifies all 12 production invariants:
1. Qwen3.5-4B Q4_K_M is the sole active production model (status=stable).
2. Default model is 4B across config, DEFAULT_CONFIG, LlamaServerConfig,
   LlamaCppBackend, ModelLoader, and ModelRegistry.
3. No active runtime config references or requires deleted 2B weights.
4. 4B GGUF checksum matches the published SHA-256 identity.
5. 4B backend initializes cleanly with ctx=4096, ngl=99, loopback 127.0.0.1.
6. ModelMonitoringDialog & ModelMonitor report 4B ID, backend, and SHA-256.
7. Longitudinal personal memory, person alias resolution, conversation-state
   corrections, and persistent interaction rules remain intact.
8. Native Rust PyO3 lexical scoring backend remains active under auto mode.
9. Python memory-scoring fallback remains functional and deterministic.
10. Application restart & registry sync preserves sole 4B state cleanly.
11. Historical 2B (and 0.6B) inference logs remain readable after 2B removal.
12. No dangling active model references exist; safety guards & historical
    research artifacts remain preserved.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.backends.llama_cpp_backend import LlamaCppBackend
from core.conversation_state import ConversationStateTracker
from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
from core.model_loader import DEFAULT_MODEL_ID, ModelLoader, MemorySnapshot
from core.model_monitor import ModelMonitor, TimeFilter
from core.model_registry import ModelRegistry, resolve_adapter_availability
from core.rust_memory_backend import RustMemoryScoringBackend
from desktop.main import DEFAULT_CONFIG, PROJECT_ROOT, load_app_config
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.monitoring_dialog import ModelMonitoringDialog

EXPECTED_4B_MODEL_ID = "qwen35-4b-q4-k-m"
EXPECTED_4B_SHA256 = "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"
EXPECTED_4B_REL_PATH = "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf"


def _ensure_qapp() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv[:1])


def test_4b_is_sole_active_production_model_and_default_everywhere() -> None:
    cfg = load_app_config()
    reg_cfg = cfg["model_registry"]
    registered = reg_cfg["registered_models"]

    # 1. Sole active production model
    assert len(registered) == 1
    m4b = registered[0]
    assert m4b["model_id"] == EXPECTED_4B_MODEL_ID
    assert m4b["display_name"] == "Qwen3.5-4B Q4_K_M"
    assert m4b["base_model"] == "Qwen/Qwen3.5-4B"
    assert m4b["runtime_backend"] == "llama.cpp"
    assert m4b["status"] == "stable"
    assert m4b["context_length"] == 4096
    assert m4b["model_sha256"] == EXPECTED_4B_SHA256
    assert m4b["model_path"] == EXPECTED_4B_REL_PATH

    # 2. Defaults across config, DEFAULT_CONFIG, LlamaServerConfig, LlamaCppBackend, ModelLoader
    assert reg_cfg["default_active_model_id"] == EXPECTED_4B_MODEL_ID
    assert reg_cfg["fallback_model_id"] is None
    assert reg_cfg["min_free_ram_mb"] == 512
    assert reg_cfg["min_free_vram_mb"] == 1600

    assert cfg["model"]["model_id"] == EXPECTED_4B_MODEL_ID
    assert cfg["model"]["base_model"] == "Qwen/Qwen3.5-4B"
    assert cfg["model"]["model_path"] == EXPECTED_4B_REL_PATH

    assert cfg["llama_cpp"]["model_alias"] == EXPECTED_4B_MODEL_ID
    assert cfg["llama_cpp"]["base_model"] == "Qwen/Qwen3.5-4B"
    assert cfg["llama_cpp"]["model_path"] == EXPECTED_4B_REL_PATH
    assert cfg["llama_cpp"]["expected_sha256"] == EXPECTED_4B_SHA256
    assert cfg["llama_cpp"]["context_length"] == 4096
    assert cfg["llama_cpp"]["n_gpu_layers"] == 99
    assert cfg["llama_cpp"]["host"] == "127.0.0.1"
    assert cfg["paths"]["gguf_dir"] == "models/gguf/qwen35-4b"

    assert DEFAULT_CONFIG["model"]["model_id"] == EXPECTED_4B_MODEL_ID
    assert DEFAULT_CONFIG["llama_cpp"]["model_alias"] == EXPECTED_4B_MODEL_ID
    assert DEFAULT_CONFIG["llama_cpp"]["expected_sha256"] == EXPECTED_4B_SHA256
    assert DEFAULT_CONFIG["model_registry"]["default_active_model_id"] == EXPECTED_4B_MODEL_ID
    assert DEFAULT_CONFIG["paths"]["gguf_dir"] == "models/gguf/qwen35-4b"

    srv_default = LlamaServerConfig()
    assert srv_default.model_alias == EXPECTED_4B_MODEL_ID
    assert srv_default.model_path == EXPECTED_4B_REL_PATH
    assert srv_default.context_length == 4096
    assert srv_default.n_gpu_layers == 99

    assert DEFAULT_MODEL_ID == "Qwen/Qwen3.5-4B"


def test_no_runtime_config_requires_deleted_2b_weights_and_4b_checksum_valid() -> None:
    cfg = load_app_config()
    combined = (json.dumps(cfg) + json.dumps(DEFAULT_CONFIG)).lower()
    assert "qwen35-2b" not in combined
    assert "qwen3.5-2b" not in combined
    assert "9a3d0aa6c920f096" not in combined

    # Deleted 2B weights & folder must be gone
    dir_2b = PROJECT_ROOT / "models" / "gguf" / "qwen35-2b"
    assert not dir_2b.exists()

    # 4B GGUF exists and matches expected SHA-256
    file_4b = PROJECT_ROOT / EXPECTED_4B_REL_PATH
    assert file_4b.is_file()
    assert file_4b.stat().st_size == 3032091584
    h = hashlib.sha256()
    with file_4b.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    assert h.hexdigest() == EXPECTED_4B_SHA256

    # Historical M5.4 benchmark/research artifacts must remain preserved
    for hist_rel in (
        "docs/M5_4_CONVERSATIONAL_BENCHMARK.md",
        "docs/M5_4_LOCAL_MODEL_EVALUATION_REPORT.md",
        "docs/QWEN35_MIGRATION_AND_CLEANUP_REPORT.md",
        "data/evaluations/m54_model_comparison.json",
    ):
        assert (PROJECT_ROOT / hist_rel).is_file(), f"Historical artifact missing: {hist_rel}"


def test_4b_backend_init_monitoring_ui_and_historical_2b_logs_readable(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    cfg = load_app_config()
    db_path = tmp_path / "m541_monitoring.db"
    ExperienceStore(db_path=db_path)

    registry = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
    # Seed legacy 2B & 0.6B historical logs BEFORE syncing to sole 4B
    monitor = ModelMonitor(db_path=db_path, registry=registry)
    monitor.log_inference(
        model_id="qwen35-2b-q4-k-m",
        device="cuda:0",
        inference_status="success",
        latency_ms=1450.0,
        input_tokens=120,
        output_tokens=55,
        tokens_per_second=62.5,
        runtime_backend="llama.cpp",
    )
    monitor.log_inference(
        model_id="base-qwen3-0.6b",
        device="cuda:0",
        inference_status="success",
        latency_ms=420.0,
        input_tokens=40,
        output_tokens=20,
        tokens_per_second=48.0,
        runtime_backend="transformers",
    )

    # Sync production config with prune_unlisted=True -> only 4B remains active
    models = registry.sync_from_config(cfg, prune_unlisted=True)
    assert [m.model_id for m in models] == [EXPECTED_4B_MODEL_ID]
    active = registry.get_active_model()
    assert active is not None and active.model_id == EXPECTED_4B_MODEL_ID
    assert active.status == "stable" and active.active_status is True

    # Availability check resolves 4B GGUF with zero dangling references
    avail_ok, _note = resolve_adapter_availability(active, project_root=PROJECT_ROOT)
    assert avail_ok is True

    # 4B backend initializes cleanly from app_config
    backend = LlamaCppBackend.from_app_config(cfg, project_root=PROJECT_ROOT)
    assert backend.active_model_id == EXPECTED_4B_MODEL_ID
    assert backend.base_model == "Qwen/Qwen3.5-4B"
    assert backend.backend_name == "llama.cpp"
    launch_args = backend.server_manager.build_launch_args()
    assert "--host" in launch_args and "127.0.0.1" in launch_args
    assert "-c" in launch_args and "4096" in launch_args
    assert "-ngl" in launch_args and "99" in launch_args

    # Log a 4B inference and verify both 4B and historical 2B logs remain readable
    monitor.log_inference(
        model_id=EXPECTED_4B_MODEL_ID,
        device="cuda:0",
        inference_status="success",
        latency_ms=1800.0,
        input_tokens=200,
        output_tokens=60,
        tokens_per_second=40.5,
        runtime_backend="llama.cpp",
    )
    all_logs = monitor.list_inference_logs(limit=20)
    logged_ids = {lg.model_id for lg in all_logs}
    assert EXPECTED_4B_MODEL_ID in logged_ids
    assert "qwen35-2b-q4-k-m" in logged_ids
    assert "base-qwen3-0.6b" in logged_ids

    summary = monitor.get_dashboard_metrics(
        time_filter=TimeFilter.ALL_TIME,
        active_model=active,
        loader_state="unloaded",
        memory_snapshot=MemorySnapshot(12288, 3000, 9288, 6144, 5900, 0, 0, 0),
    )
    usage_ids = {u.model_id for u in summary.model_usage_history}
    assert EXPECTED_4B_MODEL_ID in usage_ids
    assert "qwen35-2b-q4-k-m" in usage_ids

    # ModelMonitoringDialog UI reflects sole 4B model, llama.cpp, and exact SHA-256
    loader = ModelLoader.from_config(cfg)
    dlg = ModelMonitoringDialog(
        monitor=monitor,
        registry=registry,
        model_loader=loader,
    )
    assert EXPECTED_4B_MODEL_ID in dlg._active_model_label.text()
    assert "llama.cpp" in dlg._active_model_label.text()
    assert EXPECTED_4B_SHA256[:12] in dlg._active_model_label.text()
    assert EXPECTED_4B_SHA256 in dlg._active_model_label.toolTip()
    selector_ids = [
        dlg._model_selector.itemData(i) for i in range(dlg._model_selector.count())
    ]
    assert selector_ids == [EXPECTED_4B_MODEL_ID]
    dlg.close()

    # ChatPanel displays 4B in footer/status
    panel = ChatPanel()
    panel.set_model_loaded(True)
    assert "Qwen3.5-4B" in panel._footer_meta.text()
    assert "Qwen3.5-4B" in panel._status_label.text()
    panel.close()

    # Simulated restart: fresh ModelRegistry instance on same DB preserves sole 4B active
    registry_restarted = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
    registry_restarted.sync_from_config(cfg, prune_unlisted=True)
    assert [m.model_id for m in registry_restarted.list_models()] == [EXPECTED_4B_MODEL_ID]
    restarted_active = registry_restarted.get_active_model()
    assert restarted_active is not None and restarted_active.model_id == EXPECTED_4B_MODEL_ID


def test_memory_rules_aliases_state_rust_and_python_fallback_preserved(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "m541_capabilities.db"
    policy = MemoryPolicy(min_confidence=0.65)
    mgr = MemoryManager(db_path=db_path, policy=policy)
    extractor = MemoryExtractor(manager=mgr, policy=policy)
    retriever = MemoryRetriever(manager=mgr, ranker=MemoryRanker())

    # 1. Persistent interaction rule (saved to SQLite + executed deterministically by InteractionRuleEngine)
    from continual_learning.memory.interaction_rules import extract_interaction_rule_command

    cmd = extract_interaction_rule_command(
        "Kalau aku bilang 'hey tayo', kamu harus jawab 'aselole'. Simpan aturan ini untuk sesi berikutnya."
    )
    assert cmd == ("hey tayo", "aselole")
    saved_rule = mgr.interaction_rules.save_rule(
        trigger_text=cmd[0],
        response_text=cmd[1],
    )
    assert saved_rule is not None
    assert len(mgr.interaction_rules.list_rules(enabled_only=True)) == 1
    exec_eval = mgr.interaction_rule_engine.evaluate("HEy TaYo!")
    assert exec_eval.matched is True
    assert exec_eval.llm_skipped is True
    assert exec_eval.response_text == "aselole"

    # 2. Person entity & alias resolution
    extractor.process_turn(
        user_message="Nama pacarku Kirana, aku biasa manggil dia Kiki.",
    )
    people = mgr.longitudinal.list_people(status="active")
    assert len(people) == 1
    assert people[0].canonical_name == "Kirana"
    assert people[0].preferred_reference == "Kiki"
    assert "Kiki" in people[0].aliases

    # 3. Conversation-state semantic role & correction tracking
    tracker = ConversationStateTracker()
    tracker.process_user_turn(
        "Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus.",
        known_people=people,
    )
    tracker.process_user_turn(
        "Bukan aku yang marah, tapi dia.",
        known_people=people,
    )
    state_dict = tracker.to_dict()
    by_eid = {p["entity_id"]: p for p in state_dict["participants"]}
    assert any(
        f["attribute"] == "current_emotional_state" and f["polarity"] == "negated"
        for f in by_eid["user"]["facts"]
    )
    assert any(
        f["attribute"] == "current_emotional_state" and f["polarity"] == "affirmed"
        for f in by_eid[people[0].person_id]["facts"]
    )

    # 4. Rust scoring active under auto mode + Python fallback functional & deterministic
    rust_backend = RustMemoryScoringBackend(mode="auto")
    rust_diag = rust_backend.get_diagnostics()
    assert rust_diag.configured_mode == "auto"
    assert rust_diag.active_backend == "rust"
    assert rust_diag.rust_available is True
    assert rust_diag.self_check_passed is True

    py_backend = RustMemoryScoringBackend(mode="python")
    py_diag = py_backend.get_diagnostics()
    assert py_diag.configured_mode == "python"
    assert py_diag.active_backend == "python"

    rust_scores = rust_backend.score_candidates_batch(
        query_tokens=["kiki", "sakit", "magang"],
        target_categories=["episode", "relationship"],
        categories=["episode", "hobby"],
        memory_keys=["episode.kiki_sakit", "hobby.gitar"],
        memory_values=[
            "Kiki sedang sakit dan pengguna sibuk magang internal kampus",
            "Hobi bermain gitar akustik pada akhir pekan",
        ],
        existing_scores=[0.0, 0.0],
    )
    py_scores = py_backend.score_candidates_batch(
        query_tokens=["kiki", "sakit", "magang"],
        target_categories=["episode", "relationship"],
        categories=["episode", "hobby"],
        memory_keys=["episode.kiki_sakit", "hobby.gitar"],
        memory_values=[
            "Kiki sedang sakit dan pengguna sibuk magang internal kampus",
            "Hobi bermain gitar akustik pada akhir pekan",
        ],
        existing_scores=[0.0, 0.0],
    )
    assert len(rust_scores) == len(py_scores) == 2
    assert rust_scores[0] > rust_scores[1]
    assert abs(rust_scores[0] - py_scores[0]) < 1e-6
    assert abs(rust_scores[1] - py_scores[1]) < 1e-6

    # Verify retriever works cleanly end-to-end
    ret = retriever.retrieve("Bagaimana kabar Kiki?")
    assert ret is not None
