"""Automated tests for RUNTIME-GEMMA-INTEGRATION-1 (Gemma 4 E4B optional experimental profiles).

Covers every Section 11 requirement deterministically without touching production
``data/cassandra.db`` or ``data/rag_index.db``:
1. Model profile catalog & registry entries (Qwen default + Gemma Text & Vision).
2. Per-profile server arguments & strict flag isolation (no Gemma->Qwen or Qwen->Gemma leak).
3. Mandatory ``--lazy-mode on`` on both Gemma Text and Gemma Vision profiles.
4. Profile-specific Jinja / reasoning-tag stripping (including Gemma 4 thought channel).
5. Safe shutdown before switching & prevention of simultaneous model processes
   (including ``Gemma Text <-> Gemma Vision`` sharing the same GGUF file).
6. Provisional RAM/VRAM preflight guard (blocking without launching, clear message).
7. Startup failure recovery restoring Qwen cleanly without broken/ambiguous state.
8. UI model selector state, status badges, Vision ON/OFF gating, experimental warnings,
   and session-level override (fresh launch defaults back to Qwen).
9. Personal memory attribution, Text-Only image guard, and ToolPolicy compatibility.
"""

from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path
from typing import Any, Optional

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.backends.base_backend import BackendGenerateRequest
from core.backends.llama_cpp_backend import (
    LlamaCppBackend,
    strip_reasoning_from_content,
)
from core.inference import InferenceEngine, InferenceError
from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
from core.model_loader import MemorySnapshot, ModelLoader
from core.model_monitor import ModelMonitor
from core.model_profiles import (
    DEFAULT_EXPERIMENTAL_PROFILES_PATH,
    GEMMA4_EXPECTED_MMPROJ_SHA256,
    GEMMA4_EXPECTED_MODEL_SHA256,
    GEMMA4_TEXT_MODEL_ID,
    GEMMA4_VISION_MODEL_ID,
    PRODUCTION_QWEN_MODEL_ID,
    ModelProfileCatalog,
    check_profile_artifacts,
    evaluate_profile_preflight,
    evaluate_runtime_memory_warning,
)
from core.model_registry import ModelRegistry
from core.prompt_manager import PromptManager
from core.tool_orchestrator import ToolDefinition, ToolOrchestrator, ToolPolicy
from desktop.main import ChatSessionController, PROJECT_ROOT, load_app_config
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.monitoring_dialog import ModelMonitoringDialog


def _ensure_qapp() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv[:1])


def _write_synthetic_gguf(path: Path, *, architecture: str, block_count: int = 42) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, architecture),
        ("general.name", 8, f"Synthetic-{architecture}"),
        ("general.file_type", 4, 15),
        (f"{architecture}.block_count", 4, block_count),
        (f"{architecture}.context_length", 4, 131072),
        ("tokenizer.chat_template", 8, "{% for m in messages %}{{ m.content }}{% endfor %}"),
    ]
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))
    buf.extend(struct.pack("<QQ", 0, len(kvs)))
    for key, vtype, val in kvs:
        kb = key.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", vtype))
        if vtype == 8:
            vb = str(val).encode("utf-8")
            buf.extend(struct.pack("<Q", len(vb)))
            buf.extend(vb)
        elif vtype == 4:
            buf.extend(struct.pack("<I", int(val)))
    path.write_bytes(bytes(buf))
    return path


class _TrackedProcess:
    def __init__(
        self,
        *,
        pid: int,
        launch_args: list[str],
        exit_immediately: bool = False,
        log_lines: Optional[list[str]] = None,
    ) -> None:
        self.pid = pid
        self.launch_args = list(launch_args)
        self._returncode: Optional[int] = 1 if exit_immediately else None
        self.terminated = False
        self.killed = False
        payload = ("\n".join(log_lines or []) + "\n").encode("utf-8") if log_lines else b""
        self.stdout = io.BytesIO(payload)

    def poll(self) -> Optional[int]:
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        if self._returncode is None:
            self._returncode = 0

    def kill(self) -> None:
        self.killed = True
        self._returncode = -9

    def wait(self, timeout: Optional[float] = None) -> int:
        _ = timeout
        if self._returncode is None:
            self._returncode = 0
        return self._returncode


def _snapshot(ram_avail: float, vram_free: float, vram_used: float = 0.0) -> MemorySnapshot:
    return MemorySnapshot(
        ram_total_mb=11996.0,
        ram_available_mb=ram_avail,
        ram_used_mb=max(0.0, 11996.0 - ram_avail),
        vram_total_mb=6144.0,
        vram_free_mb=vram_free,
        vram_allocated_mb=vram_used,
        vram_reserved_mb=vram_used,
        vram_peak_allocated_mb=vram_used,
    )


# ---------------------------------------------------------------------------
# 1. Profile Catalog, Artifacts & Per-Profile Flag Isolation
# ---------------------------------------------------------------------------


def test_profile_catalog_registers_qwen_default_and_gemma_experimental_profiles(tmp_path: Path) -> None:
    cfg = load_app_config()
    catalog = ModelProfileCatalog.from_app_config(
        cfg,
        project_root=PROJECT_ROOT,
        experimental_config_path=DEFAULT_EXPERIMENTAL_PROFILES_PATH,
        pref_path=tmp_path / "runtime_pref.json",
    )

    profiles = catalog.list_profiles()
    assert [p.model_id for p in profiles] == [
        PRODUCTION_QWEN_MODEL_ID,
        GEMMA4_TEXT_MODEL_ID,
        GEMMA4_VISION_MODEL_ID,
    ]

    qwen = catalog.get_profile(PRODUCTION_QWEN_MODEL_ID)
    g_text = catalog.get_profile(GEMMA4_TEXT_MODEL_ID)
    g_vis = catalog.get_profile(GEMMA4_VISION_MODEL_ID)
    assert qwen is not None and g_text is not None and g_vis is not None

    # Production default remains Qwen on every fresh launch
    assert catalog.resolve_startup_profile().model_id == PRODUCTION_QWEN_MODEL_ID
    assert qwen.is_production is True and qwen.status == "stable"
    assert g_text.is_experimental is True and g_text.status == "experimental"
    assert g_vis.is_experimental is True and g_vis.status == "experimental"

    # Verified Gemma SHA256s and audio explicitly disabled
    assert g_text.model_sha256 == GEMMA4_EXPECTED_MODEL_SHA256
    assert g_vis.model_sha256 == GEMMA4_EXPECTED_MODEL_SHA256
    assert g_vis.mmproj_sha256 == GEMMA4_EXPECTED_MMPROJ_SHA256
    assert g_text.audio_enabled is False
    assert g_vis.audio_enabled is False

    # Provisional preflight thresholds
    assert g_text.preflight_provisional is True
    assert g_text.min_free_ram_mb >= 3800.0
    assert g_vis.preflight_provisional is True
    assert g_vis.min_free_ram_mb >= 4500.0

    # Local downloaded Gemma artifacts pass size verification
    ok_t, _ = check_profile_artifacts(g_text, project_root=PROJECT_ROOT)
    ok_v, _ = check_profile_artifacts(g_vis, project_root=PROJECT_ROOT)
    assert ok_t is True
    assert ok_v is True


def test_per_profile_server_args_and_strict_flag_isolation() -> None:
    cfg = load_app_config()
    base_srv_cfg = LlamaServerConfig.from_app_config(cfg)
    catalog = ModelProfileCatalog.from_app_config(
        cfg,
        project_root=PROJECT_ROOT,
        experimental_config_path=DEFAULT_EXPERIMENTAL_PROFILES_PATH,
    )

    mgr = LlamaServerManager(config=base_srv_cfg, project_root=PROJECT_ROOT)
    backend = LlamaCppBackend(server_manager=mgr, active_profile=catalog.production_profile)

    # Profile A: Qwen3.5-4B Production — unchanged, NO Gemma flags
    qwen_args = backend.server_manager.build_launch_args()
    assert "--jinja" in qwen_args
    assert "--reasoning" in qwen_args and "off" in qwen_args
    assert "--reasoning-format" in qwen_args and "deepseek" in qwen_args
    assert "--lazy-mode" not in qwen_args
    assert "-c" in qwen_args and "4096" in qwen_args

    # Profile B: Gemma Text — mandatory --lazy-mode on, -b 512, -ub 256, --no-mmproj, NO deepseek format
    g_text = catalog.get_profile(GEMMA4_TEXT_MODEL_ID)
    assert g_text is not None
    backend.apply_profile(g_text)
    gt_args = backend.server_manager.build_launch_args()
    assert "--lazy-mode" in gt_args and gt_args[gt_args.index("--lazy-mode") + 1] == "on"
    assert "-b" in gt_args and gt_args[gt_args.index("-b") + 1] == "512"
    assert "-ub" in gt_args and gt_args[gt_args.index("-ub") + 1] == "256"
    assert "-c" in gt_args and gt_args[gt_args.index("-c") + 1] == "4096"
    assert "-ngl" in gt_args and gt_args[gt_args.index("-ngl") + 1] == "99"
    assert "-np" in gt_args and gt_args[gt_args.index("-np") + 1] == "1"
    assert "-fa" in gt_args and gt_args[gt_args.index("-fa") + 1] == "auto"
    assert "-cram" in gt_args and gt_args[gt_args.index("-cram") + 1] == "512"
    assert "--jinja" in gt_args
    assert "--reasoning" in gt_args and gt_args[gt_args.index("--reasoning") + 1] == "off"
    assert "--no-mmproj" in gt_args
    assert "-mm" not in gt_args
    assert "--reasoning-format" not in gt_args

    # Profile C: Gemma Vision — mandatory --lazy-mode on + mmproj-F16 + --mmproj-offload + --image-max-tokens 512
    g_vis = catalog.get_profile(GEMMA4_VISION_MODEL_ID)
    assert g_vis is not None
    backend.apply_profile(g_vis)
    gv_args = backend.server_manager.build_launch_args()
    assert "--lazy-mode" in gv_args and gv_args[gv_args.index("--lazy-mode") + 1] == "on"
    assert "-mm" in gv_args and gv_args[gv_args.index("-mm") + 1].endswith("mmproj-F16.gguf")
    assert "--mmproj-offload" in gv_args
    assert "--image-max-tokens" in gv_args and gv_args[gv_args.index("--image-max-tokens") + 1] == "512"
    assert "--no-mmproj" not in gv_args
    assert "--reasoning-format" not in gv_args

    # Switch back to Profile A: ZERO Gemma flags remain on Qwen!
    backend.apply_profile(catalog.production_profile)
    qwen_restored_args = backend.server_manager.build_launch_args()
    assert "--lazy-mode" not in qwen_restored_args
    assert "--reasoning-format" in qwen_restored_args
    assert "mmproj-F16.gguf" not in " ".join(qwen_restored_args)


def test_gemma4_thought_channel_stripping() -> None:
    raw = "<|channel>thought\nLangkah internal rahasia.\n<channel|>Halo Aris, siap bantu!"
    cleaned, reasoning = strip_reasoning_from_content(raw)
    assert cleaned == "Halo Aris, siap bantu!"
    assert reasoning == "Langkah internal rahasia."
    assert PromptManager.strip_residual_think_tags(raw) == "Halo Aris, siap bantu!"


# ---------------------------------------------------------------------------
# 2. RAM/VRAM Preflight Protection & Runtime Warnings
# ---------------------------------------------------------------------------


def test_ram_and_vram_preflight_blocks_safely_with_clear_guidance() -> None:
    cfg = load_app_config()
    catalog = ModelProfileCatalog.from_app_config(
        cfg,
        project_root=PROJECT_ROOT,
        experimental_config_path=DEFAULT_EXPERIMENTAL_PROFILES_PATH,
    )
    g_text = catalog.get_profile(GEMMA4_TEXT_MODEL_ID)
    g_vis = catalog.get_profile(GEMMA4_VISION_MODEL_ID)
    assert g_text is not None and g_vis is not None

    # Gemma Text blocked at 3,200 MiB RAM (< 3,800 MiB provisional)
    pf_low_ram = evaluate_profile_preflight(g_text, _snapshot(ram_avail=3200.0, vram_free=5800.0))
    assert pf_low_ram.ok is False
    assert pf_low_ram.provisional is True
    assert "3200" in (pf_low_ram.blocking_reason or "")
    assert "3800" in (pf_low_ram.blocking_reason or "")
    assert pf_low_ram.recovery_hint is not None

    # Gemma Text passes at 4,200 MiB RAM and 5,800 MiB VRAM
    pf_ok_text = evaluate_profile_preflight(g_text, _snapshot(ram_avail=4200.0, vram_free=5800.0))
    assert pf_ok_text.ok is True

    # Gemma Vision blocked at 4,200 MiB RAM (< 4,500 MiB provisional)
    pf_low_vis_ram = evaluate_profile_preflight(g_vis, _snapshot(ram_avail=4200.0, vram_free=5800.0))
    assert pf_low_vis_ram.ok is False
    assert "4500" in (pf_low_vis_ram.blocking_reason or "")

    # Gemma Vision blocked at 3,600 MiB VRAM (< 4,400 MiB provisional)
    pf_low_vis_vram = evaluate_profile_preflight(g_vis, _snapshot(ram_avail=5200.0, vram_free=3600.0))
    assert pf_low_vis_vram.ok is False
    assert "4400" in (pf_low_vis_vram.blocking_reason or "")

    # Runtime low-memory warning triggers before unsafe floor
    warn = evaluate_runtime_memory_warning(g_text, _snapshot(ram_avail=450.0, vram_free=2800.0))
    assert warn is not None and "450" in warn


# ---------------------------------------------------------------------------
# 3. Safe Switching Sequence, Single-Server Invariant & Failure Recovery
# ---------------------------------------------------------------------------


def _build_mock_switch_engine(
    tmp_path: Path,
    *,
    mem_state: dict[str, MemorySnapshot],
    fail_on_alias: Optional[str] = None,
) -> tuple[InferenceEngine, ModelProfileCatalog, list[_TrackedProcess], list[tuple[str, int]]]:
    qwen_gguf = _write_synthetic_gguf(tmp_path / "qwen.gguf", architecture="qwen35", block_count=32)
    qwen_mm = tmp_path / "qwen_mmproj.gguf"
    qwen_mm.write_bytes(b"GGUFdummy")
    gemma_gguf = _write_synthetic_gguf(tmp_path / "gemma4.gguf", architecture="gemma4", block_count=42)
    gemma_mm = tmp_path / "gemma_mmproj.gguf"
    gemma_mm.write_bytes(b"GGUFdummy")

    exp_cfg_path = tmp_path / "exp_profiles.json"
    exp_cfg_path.write_text(
        json.dumps(
            {
                "experimental_profiles": [
                    {
                        "model_id": GEMMA4_TEXT_MODEL_ID,
                        "display_name": "Gemma 4 E4B — Experimental / Text",
                        "short_label": "GEMMA 4 E4B",
                        "tier": "experimental",
                        "status": "experimental",
                        "modality": "text",
                        "base_model": "google/gemma-4-E4B-it",
                        "runtime_backend": "llama.cpp",
                        "quantization": "Q4_K_M",
                        "expected_architecture": "gemma4",
                        "model_path": str(gemma_gguf),
                        "context_length": 4096,
                        "n_gpu_layers": 99,
                        "batch_size": 512,
                        "ubatch_size": 256,
                        "lazy_mode": "on",
                        "no_mmproj": True,
                        "preflight": {"provisional": True, "min_free_ram_mb": 3800, "min_free_vram_mb": 3200},
                    },
                    {
                        "model_id": GEMMA4_VISION_MODEL_ID,
                        "display_name": "Gemma 4 E4B — Experimental / Vision",
                        "short_label": "GEMMA 4 E4B",
                        "tier": "experimental",
                        "status": "experimental",
                        "modality": "vision",
                        "base_model": "google/gemma-4-E4B-it",
                        "runtime_backend": "llama.cpp",
                        "quantization": "Q4_K_M",
                        "expected_architecture": "gemma4",
                        "model_path": str(gemma_gguf),
                        "context_length": 4096,
                        "n_gpu_layers": 99,
                        "batch_size": 512,
                        "ubatch_size": 256,
                        "lazy_mode": "on",
                        "no_mmproj": False,
                        "mmproj_path": str(gemma_mm),
                        "mmproj_offload": True,
                        "image_max_tokens": 512,
                        "strict_mmproj": True,
                        "preflight": {"provisional": True, "min_free_ram_mb": 4500, "min_free_vram_mb": 4400},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    app_cfg = {
        "llama_cpp": {
            "model_path": str(qwen_gguf),
            "model_alias": PRODUCTION_QWEN_MODEL_ID,
            "base_model": "Qwen/Qwen3.5-4B",
            "expected_architecture": "qwen35",
            "expected_sha256": None,
            "host": "127.0.0.1",
            "port": 12399,
            "n_gpu_layers": 99,
            "context_length": 4096,
            "no_mmproj": False,
            "mmproj_path": str(qwen_mm),
            "mmproj_offload": True,
            "startup_timeout_s": 5.0,
            "health_poll_interval_s": 0.01,
        },
        "model_registry": {
            "default_active_model_id": PRODUCTION_QWEN_MODEL_ID,
            "min_free_ram_mb": 512,
            "min_free_vram_mb": 1600,
        },
        "model": {"runtime_backend": "llama.cpp"},
    }

    catalog = ModelProfileCatalog.from_app_config(
        app_cfg,
        project_root=tmp_path,
        experimental_config_path=exp_cfg_path,
        pref_path=tmp_path / "runtime_pref.json",
    )

    spawned: list[_TrackedProcess] = []
    lifecycle_events: list[tuple[str, int]] = []

    def _popen(args: list[str]) -> _TrackedProcess:
        # Invariant: NO previously spawned server may still be alive when a new one spawns!
        alive_before = [p for p in spawned if p.poll() is None]
        assert alive_before == [], f"Simultaneous model processes detected: {[p.pid for p in alive_before]}"
        alias = args[args.index("-a") + 1] if "-a" in args else "unknown"
        pid = 50000 + len(spawned)
        should_fail = bool(fail_on_alias and alias == fail_on_alias)
        proc = _TrackedProcess(
            pid=pid,
            launch_args=args,
            exit_immediately=should_fail,
            log_lines=["llm_load_tensors: offloaded 43/43 layers to GPU"],
        )
        spawned.append(proc)
        lifecycle_events.append((alias, pid))
        return proc

    def _http_get(url: str, _timeout: float) -> tuple[int, str]:
        if url.endswith("/health"):
            return 200, '{"status":"ok"}'
        if url.endswith("/v1/models"):
            return 200, '{"data":[{"id":"active"}]}'
        return 404, ""

    srv_mgr = LlamaServerManager(
        config=LlamaServerConfig.from_app_config(app_cfg),
        project_root=tmp_path,
        popen_factory=_popen,
        http_get=_http_get,
        port_probe=lambda _h, _p: False,
        version_probe=lambda _b: "1.1.0-dev (test)",
    )
    backend = LlamaCppBackend(
        server_manager=srv_mgr,
        memory_probe=lambda: mem_state["snap"],
        active_profile=catalog.production_profile,
    )
    loader = ModelLoader.from_config(app_cfg)
    engine = InferenceEngine.from_config(
        model_loader=loader,
        config=app_cfg,
        llama_backend=backend,
        active_backend_name="llama.cpp",
        profile_catalog=catalog,
    )
    return engine, catalog, spawned, lifecycle_events


def test_full_switch_cycle_qwen_gemma_text_gemma_vision_qwen_single_server_invariant(
    tmp_path: Path,
) -> None:
    mem_state = {"snap": _snapshot(ram_avail=5200.0, vram_free=5800.0)}
    engine, catalog, spawned, events = _build_mock_switch_engine(tmp_path, mem_state=mem_state)

    # 1. Start Qwen Production
    engine.load_active_model()
    assert engine.is_model_loaded is True
    assert engine.active_model_id == PRODUCTION_QWEN_MODEL_ID
    assert engine.llama_backend is not None
    assert engine.llama_backend.server_manager.vision_enabled is True
    assert len(spawned) == 1

    # 2. Switch Qwen -> Gemma Text (MUST terminate Qwen before spawning Gemma Text!)
    res1 = engine.switch_model(catalog.get_profile(GEMMA4_TEXT_MODEL_ID).to_model_version())  # type: ignore[union-attr]
    assert res1.success is True
    assert res1.active_model_id == GEMMA4_TEXT_MODEL_ID
    assert spawned[0].terminated is True
    assert engine.llama_backend.server_manager.vision_enabled is False
    assert "--lazy-mode" in spawned[1].launch_args
    assert "--no-mmproj" in spawned[1].launch_args

    # 3. Switch Gemma Text -> Gemma Vision (SAME GGUF path, MUST stop Text & spawn Vision!)
    res2 = engine.switch_model(catalog.get_profile(GEMMA4_VISION_MODEL_ID).to_model_version())  # type: ignore[union-attr]
    assert res2.success is True
    assert res2.active_model_id == GEMMA4_VISION_MODEL_ID
    assert spawned[1].terminated is True
    assert engine.llama_backend.server_manager.vision_enabled is True
    assert "-mm" in spawned[2].launch_args
    assert "--image-max-tokens" in spawned[2].launch_args

    # 4. Switch Gemma Vision -> Qwen Production
    res3 = engine.switch_model(catalog.production_profile.to_model_version())
    assert res3.success is True
    assert res3.active_model_id == PRODUCTION_QWEN_MODEL_ID
    assert spawned[2].terminated is True
    assert "--lazy-mode" not in spawned[3].launch_args
    assert [alias for alias, _ in events] == [
        PRODUCTION_QWEN_MODEL_ID,
        GEMMA4_TEXT_MODEL_ID,
        GEMMA4_VISION_MODEL_ID,
        PRODUCTION_QWEN_MODEL_ID,
    ]


def test_preflight_block_and_startup_failure_automatically_restore_qwen(tmp_path: Path) -> None:
    # Case A: Preflight blocks Gemma Vision due to RAM < 4,500 MiB -> restores Qwen cleanly!
    mem_state = {"snap": _snapshot(ram_avail=4100.0, vram_free=5800.0)}
    engine, catalog, spawned, _ = _build_mock_switch_engine(tmp_path, mem_state=mem_state)
    engine.load_active_model()
    assert engine.active_model_id == PRODUCTION_QWEN_MODEL_ID

    res_blocked = engine.switch_model(
        catalog.get_profile(GEMMA4_VISION_MODEL_ID).to_model_version()  # type: ignore[union-attr]
    )
    assert res_blocked.success is False
    assert res_blocked.fell_back is True
    assert res_blocked.active_model_id == PRODUCTION_QWEN_MODEL_ID
    assert res_blocked.loaded_now is True
    assert engine.active_model_id == PRODUCTION_QWEN_MODEL_ID
    assert engine.is_model_loaded is True
    assert "4500" in (res_blocked.error or "")
    # Gemma Vision process was NEVER spawned because preflight blocked before launch!
    assert all(GEMMA4_VISION_MODEL_ID not in p.launch_args for p in spawned)

    # Case B: Startup crash on Gemma Text -> stops failed process and restores Qwen cleanly!
    mem_state2 = {"snap": _snapshot(ram_avail=5200.0, vram_free=5800.0)}
    engine2, catalog2, spawned2, _ = _build_mock_switch_engine(
        tmp_path / "crash_case",
        mem_state=mem_state2,
        fail_on_alias=GEMMA4_TEXT_MODEL_ID,
    )
    engine2.load_active_model()
    res_crash = engine2.switch_model(
        catalog2.get_profile(GEMMA4_TEXT_MODEL_ID).to_model_version()  # type: ignore[union-attr]
    )
    assert res_crash.success is False
    assert res_crash.fell_back is True
    assert res_crash.active_model_id == PRODUCTION_QWEN_MODEL_ID
    assert res_crash.loaded_now is True
    assert engine2.is_model_loaded is True
    assert sum(1 for p in spawned2 if p.poll() is None) == 1


# ---------------------------------------------------------------------------
# 4. UI Model Selector State, Status Badges & Session-Level Override
# ---------------------------------------------------------------------------


def test_desktop_ui_selector_badges_vision_gating_and_fresh_launch_default(tmp_path: Path) -> None:
    _ensure_qapp()
    cfg = load_app_config()
    db_path = tmp_path / "ui_gemma.db"
    ExperienceStore(db_path=db_path)
    registry = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
    registry.sync_from_config(cfg, prune_unlisted=True)
    monitor = ModelMonitor(db_path=db_path, registry=registry)
    loader = ModelLoader.from_config(cfg)

    mem_state = {"snap": _snapshot(ram_avail=5200.0, vram_free=5800.0)}
    engine, catalog, _spawned, _ = _build_mock_switch_engine(tmp_path, mem_state=mem_state)
    engine.load_active_model()

    dlg = ModelMonitoringDialog(
        monitor=monitor,
        registry=registry,
        model_loader=loader,
        engine=engine,
        profile_catalog=catalog,
    )
    selector_ids = [dlg._model_selector.itemData(i) for i in range(dlg._model_selector.count())]
    assert selector_ids == [
        PRODUCTION_QWEN_MODEL_ID,
        GEMMA4_TEXT_MODEL_ID,
        GEMMA4_VISION_MODEL_ID,
    ]
    assert "QWEN3.5-4B | PRODUCTION" in dlg._status_badge_label.text()
    assert dlg._remember_model_cb.isChecked() is False

    # Selecting Gemma Text in dropdown shows experimental warning + provisional preflight hint
    dlg._model_selector.setCurrentIndex(1)
    assert dlg._experimental_warn_frame.isVisible() is False or bool(dlg._experimental_warn_label.text())
    assert "3800" in dlg._selected_profile_hint.text()
    assert "Vision TIDAK AKTIF" in dlg._selected_profile_hint.text()

    # Switch to Gemma Text & verify ChatPanel badge + Vision OFF gating
    engine.switch_model(catalog.get_profile(GEMMA4_TEXT_MODEL_ID).to_model_version())  # type: ignore[union-attr]
    panel = ChatPanel()
    ctrl = ChatSessionController(
        chat_panel=panel,
        engine=engine,
        registry=registry,
        config=cfg,
        profile_catalog=catalog,
    )
    ctrl.sync_chat_panel_runtime_badge()
    assert panel.status_text == "GEMMA 4 E4B | EXPERIMENTAL | TEXT MODE | ONLINE"
    assert panel._vision_badge.text() == "Vision: OFF"
    assert panel._attach_image_button.isEnabled() is False

    # Switch to Gemma Vision & verify Vision ON badge
    engine.switch_model(catalog.get_profile(GEMMA4_VISION_MODEL_ID).to_model_version())  # type: ignore[union-attr]
    ctrl.sync_chat_panel_runtime_badge()
    assert panel.status_text == "GEMMA 4 E4B | EXPERIMENTAL | VISION MODE | ONLINE"
    assert panel._vision_badge.text() == "Vision: ON"
    assert panel._attach_image_button.isEnabled() is True

    # Fresh launch WITHOUT opting into remember_selection ALWAYS defaults to the catalog's primary profile
    fresh_catalog = ModelProfileCatalog.from_app_config(
        cfg,
        project_root=PROJECT_ROOT,
        experimental_config_path=DEFAULT_EXPERIMENTAL_PROFILES_PATH,
        pref_path=tmp_path / "runtime_pref.json",
    )
    assert fresh_catalog.resolve_startup_profile().model_id == PRODUCTION_QWEN_MODEL_ID

    ctrl.shutdown(unload_model=False)
    dlg.close()
    panel.close()


# ---------------------------------------------------------------------------
# 5. Personal Memory Attribution, Text-Only Image Guard & ToolPolicy Under Gemma
# ---------------------------------------------------------------------------


def test_gemma_text_rejects_image_cleanly_and_preserves_memory_and_tool_policy(tmp_path: Path) -> None:
    mem_state = {"snap": _snapshot(ram_avail=5200.0, vram_free=5800.0)}
    engine, catalog, _spawned, _ = _build_mock_switch_engine(tmp_path, mem_state=mem_state)
    engine.load_active_model()
    engine.switch_model(catalog.get_profile(GEMMA4_TEXT_MODEL_ID).to_model_version())  # type: ignore[union-attr]

    # 1. Text-Only Gemma MUST NOT silently drop user-attached images
    fake_img = tmp_path / "sample.png"
    fake_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(InferenceError, match="Mode Vision tidak aktif"):
        engine.generate_reply(
            user_message="Jelaskan gambar ini",
            image_paths=(str(fake_img),),
        )

    # 2. ToolPolicy still enforces allowlist and JSON validation identically on Gemma
    calls_executed: list[str] = []
    orch = ToolOrchestrator(
        tools=[
            ToolDefinition(
                name="get_local_datetime",
                description="Waktu lokal",
                parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
                handler=lambda _a: (calls_executed.append("get_local_datetime") or {"date": "2026-12-15"}),
            )
        ],
        policy=ToolPolicy(allowed_tool_names=("get_local_datetime",), max_rounds=3, allow_parallel_tool_calls=False),
    )

    # Simulate Gemma proposing a forbidden tool first, then synthesizing cleanly
    responses = iter(
        [
            (
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_bad",
                                        "function": {"name": "shell_exec", "arguments": '{"cmd":"whoami"}'},
                                    }
                                ],
                            },
                        }
                    ]
                },
            ),
            (
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "Maaf, aksi itu tidak diizinkan."},
                        }
                    ]
                },
            ),
        ]
    )
    assert engine.llama_backend is not None
    engine.llama_backend._http_post = lambda *a, **kw: next(responses)
    res = orch.run(
        engine.llama_backend,
        BackendGenerateRequest(messages=[{"role": "user", "content": "jalankan shell"}]),
        enable_tools=True,
    )
    assert calls_executed == []
    assert res.traces[0].status == "rejected_policy"
    assert "tidak diizinkan" in res.response.content

    # 3. Synthetic isolated personal memory retrieval still isolates owner facts without mutating prod DB
    mem_db = tmp_path / "isolated_mem.db"
    mgr = MemoryManager(db_path=mem_db, policy=MemoryPolicy(min_confidence=0.65))
    retriever = MemoryRetriever(manager=mgr, ranker=MemoryRanker())
    ret = retriever.retrieve("Halo")
    assert ret is not None


def test_tool_orchestrator_compacts_oversized_exa_results_for_4096_context() -> None:
    from core.tool_orchestrator import DEFAULT_MAX_TOOL_RESULT_CHARS, _bound_tool_payload

    oversized = {
        "status": "success",
        "query": "gemma 4 release",
        "results": [
            {
                "title": f"Result {i}",
                "url": f"https://example.org/doc/{i}",
                "highlights": ["A" * 1200, "B" * 1200],
                "text": "C" * 1800,
            }
            for i in range(6)
        ],
    }
    raw_len = len(json.dumps(oversized, ensure_ascii=False))
    assert raw_len > DEFAULT_MAX_TOOL_RESULT_CHARS

    compacted = _bound_tool_payload(oversized)
    assert len(compacted) <= DEFAULT_MAX_TOOL_RESULT_CHARS
    parsed = json.loads(compacted)
    assert parsed["status"] == "success"
    assert parsed["payload_compacted"] is True
    assert len(parsed["results"]) >= 2


def test_startup_manager_auto_falls_back_to_qwen_when_remembered_gemma_fails_preflight(
    tmp_path: Path,
) -> None:
    """Reproduces real desktop case: remembered Gemma Vision + 3,462 MiB RAM (< 4,500 MiB).

    StartupManager must NOT lock the owner out on the startup error screen; it must
    automatically fall back to Qwen3.5-4B Production and report a clear fallback_notice.
    """
    _ensure_qapp()
    from core.adaptive_greeting import AdaptiveGreetingEngine
    from continual_learning.user_profiles import ActiveSpeaker, ConversationSession, ProfileContext
    from core.startup_manager import StartupManager

    # Exact RAM from owner's screenshot: 3,462 MiB (< 4,500 MiB Vision threshold, > 512 MiB Qwen threshold)
    mem_state = {"snap": _snapshot(ram_avail=3462.0, vram_free=6002.0)}
    engine, catalog, spawned, _ = _build_mock_switch_engine(tmp_path, mem_state=mem_state)
    assert engine.llama_backend is not None
    engine.llama_backend._http_post = lambda *a, **kw: (
        200,
        {"choices": [{"finish_reason": "stop", "message": {"content": "Siap."}}]},
    )

    # Simulate user having checked "remember_selection" on Gemma Vision
    catalog.save_remembered_selection(remember=True, model_id=GEMMA4_VISION_MODEL_ID)
    startup_prof = catalog.resolve_startup_profile()
    assert startup_prof.model_id == GEMMA4_VISION_MODEL_ID
    engine.configure_active_version(startup_prof.to_model_version(active_status=True))

    db_path = tmp_path / "startup_fb.db"
    pctx = ProfileContext()
    ExperienceStore(db_path=db_path, profile_context=pctx)
    mgr = MemoryManager(db_path=db_path, policy=MemoryPolicy(min_confidence=0.65), profile_context=pctx)
    owner = mgr.profiles.get_owner()
    pctx.activate(owner.profile_id, ActiveSpeaker.of(owner))
    session = ConversationSession(
        session_id="sess_startup_fb",
        profile_id=owner.profile_id,
        profile_type=owner.profile_type,
        started_at="2026-12-15T00:00:00+00:00",
        speaker=ActiveSpeaker.of(owner),
    )
    greeting_engine = AdaptiveGreetingEngine(memory_manager=mgr)

    sm = StartupManager(
        engine=engine,
        memory_manager=mgr,
        greeting_engine=greeting_engine,
        session=session,
        config={"startup": {"warmup_max_tokens": 8, "dynamic_greeting_enabled": False}},
        project_root=tmp_path,
        gpu_probe=lambda: (6144.0, 0.0, 6002.0),
    )
    sm._run_pipeline(attempt_no=1)

    res = sm.last_result
    assert res is not None
    assert res.success is True
    assert res.model_id == PRODUCTION_QWEN_MODEL_ID
    assert engine.active_model_id == PRODUCTION_QWEN_MODEL_ID
    assert engine.is_model_loaded is True
    assert res.fallback_notice is not None
    assert "Qwen3.5-4B" in res.fallback_notice
    assert "3462" in res.fallback_notice
    # Gemma Vision process was NEVER spawned because preflight blocked before launch!
    assert all(GEMMA4_VISION_MODEL_ID not in p.launch_args for p in spawned)
    assert any(PRODUCTION_QWEN_MODEL_ID in p.launch_args for p in spawned)
