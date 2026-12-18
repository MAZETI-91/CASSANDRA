"""Milestone 1 Automated Tests — Gemma-First Full-VRAM D3 Primary Runtime + Qwen Fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.backends.llama_cpp_backend import LlamaCppBackend
from core.inference import InferenceEngine
from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
from core.model_loader import MemorySnapshot, ModelLoader
from core.model_profiles import (
    FALLBACK_MODEL_ID,
    GEMMA4_D3_OVERRIDE_TENSOR,
    GEMMA4_EXPECTED_MMPROJ_SHA256,
    GEMMA4_EXPECTED_MODEL_SHA256,
    GEMMA4_FULL_VRAM_MODEL_ID,
    GEMMA4_TEXT_MODEL_ID,
    GEMMA4_VISION_MODEL_ID,
    PRIMARY_MODEL_ID,
    PRODUCTION_QWEN_MODEL_ID,
    ModelProfileCatalog,
    check_profile_artifacts,
)
from desktop.main import PROJECT_ROOT, load_app_config


def _snap(ram: float, vram_free: float, vram_used: float = 0.0) -> MemorySnapshot:
    return MemorySnapshot(
        ram_total_mb=11996.0,
        ram_available_mb=ram,
        ram_used_mb=max(0.0, 11996.0 - ram),
        vram_total_mb=6144.0,
        vram_free_mb=vram_free,
        vram_allocated_mb=vram_used,
        vram_reserved_mb=vram_used,
        vram_peak_allocated_mb=vram_used,
    )


def test_gemma_full_vram_d3_is_primary_default_and_qwen_is_preserved_fallback(tmp_path: Path) -> None:
    cfg = load_app_config()
    catalog = ModelProfileCatalog.from_app_config(
        cfg,
        project_root=PROJECT_ROOT,
        pref_path=tmp_path / "runtime_pref.json",
    )

    assert catalog.primary_profile.model_id == PRIMARY_MODEL_ID == GEMMA4_FULL_VRAM_MODEL_ID
    assert catalog.fallback_profile.model_id == FALLBACK_MODEL_ID == PRODUCTION_QWEN_MODEL_ID
    assert catalog.vision_profile is not None
    assert catalog.vision_profile.model_id == GEMMA4_VISION_MODEL_ID

    # Fresh launch MUST start Gemma Full-VRAM Text as default
    startup = catalog.resolve_startup_profile()
    assert startup.model_id == GEMMA4_FULL_VRAM_MODEL_ID
    assert startup.tier == "primary"
    assert startup.status == "stable"
    assert startup.is_full_vram is True
    assert startup.model_sha256 == GEMMA4_EXPECTED_MODEL_SHA256
    assert startup.audio_enabled is False

    # All 4 profiles registered cleanly in priority order
    ids = [p.model_id for p in catalog.list_profiles()]
    assert ids == [
        GEMMA4_FULL_VRAM_MODEL_ID,
        GEMMA4_VISION_MODEL_ID,
        PRODUCTION_QWEN_MODEL_ID,
        GEMMA4_TEXT_MODEL_ID,
    ]

    # Exact local artifacts present
    assert check_profile_artifacts(startup, project_root=PROJECT_ROOT)[0] is True
    assert check_profile_artifacts(catalog.fallback_profile, project_root=PROJECT_ROOT)[0] is True
    assert check_profile_artifacts(catalog.vision_profile, project_root=PROJECT_ROOT)[0] is True
    assert catalog.vision_profile.mmproj_sha256 == GEMMA4_EXPECTED_MMPROJ_SHA256


def test_primary_d3_exact_launch_flags_and_strict_isolation() -> None:
    cfg = load_app_config()
    catalog = ModelProfileCatalog.from_app_config(cfg, project_root=PROJECT_ROOT)
    mgr = LlamaServerManager(config=LlamaServerConfig.from_app_config(cfg), project_root=PROJECT_ROOT)
    backend = LlamaCppBackend(server_manager=mgr, active_profile=catalog.primary_profile)
    backend.apply_profile(catalog.primary_profile)

    args = backend.server_manager.build_launch_args()

    # Exact Section 1.2 verified D3 configuration — MUST NOT drift to D4 or omit any flag
    assert args[args.index("-c") + 1] == "4096"
    assert args[args.index("-b") + 1] == "256"
    assert args[args.index("-ub") + 1] == "128"
    assert args[args.index("-np") + 1] == "1"
    assert args[args.index("-ngl") + 1] == "99"
    assert args[args.index("--lazy-mode") + 1] == "off"
    assert args[args.index("--load-mode") + 1] == "dio"
    assert args[args.index("-fit") + 1] == "off"
    assert args[args.index("-ot") + 1] == GEMMA4_D3_OVERRIDE_TENSOR
    assert "--no-mmproj" in args
    assert "--jinja" in args
    assert args[args.index("--reasoning") + 1] == "off"
    assert args[args.index("-fa") + 1] == "auto"
    assert args[args.index("-cram") + 1] == "512"
    assert "--reasoning-format" not in args

    # Switching to Qwen fallback strips ALL Gemma D3 flags completely
    backend.apply_profile(catalog.fallback_profile)
    q_args = backend.server_manager.build_launch_args()
    assert "--lazy-mode" not in q_args
    assert "--load-mode" not in q_args
    assert "-fit" not in q_args
    assert "-ot" not in q_args
    assert "--reasoning-format" in q_args

    # Switching to Gemma Hybrid Vision keeps --lazy-mode on & mmproj-F16, ZERO D3 overrides
    assert catalog.vision_profile is not None
    backend.apply_profile(catalog.vision_profile)
    v_args = backend.server_manager.build_launch_args()
    assert v_args[v_args.index("--lazy-mode") + 1] == "on"
    assert "--load-mode" not in v_args
    assert "-ot" not in v_args
    assert "-mm" in v_args and v_args[v_args.index("-mm") + 1].endswith("mmproj-F16.gguf")


def test_startup_auto_fallback_from_gemma_full_vram_to_qwen_when_vram_occupied(tmp_path: Path) -> None:
    """If another GPU app occupies VRAM (< 5,200 MiB free), StartupManager falls back cleanly to Qwen3.5-4B."""
    import io
    import sys
    from PySide6.QtWidgets import QApplication
    from continual_learning.experience_store import ExperienceStore
    from continual_learning.memory.memory_manager import MemoryManager
    from continual_learning.memory.memory_policy import MemoryPolicy
    from continual_learning.user_profiles import ActiveSpeaker, ConversationSession, ProfileContext
    from core.adaptive_greeting import AdaptiveGreetingEngine
    from core.startup_manager import StartupManager

    QApplication.instance() or QApplication(sys.argv[:1])
    cfg = load_app_config()
    catalog = ModelProfileCatalog.from_app_config(cfg, project_root=PROJECT_ROOT, pref_path=tmp_path / "pref.json")

    spawned: list[Any] = []

    class _Proc:
        def __init__(self, args: list[str], pid: int) -> None:
            self.pid = pid
            self.launch_args = args
            self._rc = None
            self.stdout = io.BytesIO(
                b"load_tensors: offloaded 33/33 layers to GPU\n"
                b"load_tensors: CUDA0 model buffer size = 2881.20 MiB\n"
            )

        def poll(self):
            return self._rc

        def terminate(self):
            self._rc = 0

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            self._rc = 0
            return 0

    def _popen(args: list[str]) -> _Proc:
        p = _Proc(args, 70000 + len(spawned))
        spawned.append(p)
        return p

    srv = LlamaServerManager(
        config=LlamaServerConfig.from_app_config(cfg),
        project_root=PROJECT_ROOT,
        popen_factory=_popen,
        http_get=lambda u, t: (200, '{"status":"ok"}' if u.endswith("/health") else '{"data":[{"id":"m"}]}'),
        port_probe=lambda h, p: False,
        version_probe=lambda b: "1.1.0-dev (test)",
        verify_gguf_header=False,
    )
    # Only 3,800 MiB VRAM free -> blocks Gemma Full-VRAM (needs 5,200 MiB), allows Qwen Fallback (needs 1,600 MiB)!
    backend = LlamaCppBackend(
        server_manager=srv,
        memory_probe=lambda: _snap(ram=4000.0, vram_free=3800.0, vram_used=2200.0),
        active_profile=catalog.primary_profile,
    )
    backend._http_post = lambda *a, **kw: (
        200,
        {"choices": [{"finish_reason": "stop", "message": {"content": "Siap."}}]},
    )
    engine = InferenceEngine.from_config(
        model_loader=ModelLoader.from_config(cfg),
        config=cfg,
        llama_backend=backend,
        active_backend_name="llama.cpp",
        profile_catalog=catalog,
    )
    engine.configure_active_version(catalog.primary_profile.to_model_version(active_status=True))

    db_path = tmp_path / "primary_fb.db"
    pctx = ProfileContext()
    ExperienceStore(db_path=db_path, profile_context=pctx)
    mgr = MemoryManager(db_path=db_path, policy=MemoryPolicy(min_confidence=0.65), profile_context=pctx)
    owner = mgr.profiles.get_owner()
    pctx.activate(owner.profile_id, ActiveSpeaker.of(owner))
    session = ConversationSession(
        session_id="sess_primary_fb",
        profile_id=owner.profile_id,
        profile_type=owner.profile_type,
        started_at="2026-12-15T00:00:00+00:00",
        speaker=ActiveSpeaker.of(owner),
    )

    sm = StartupManager(
        engine=engine,
        memory_manager=mgr,
        greeting_engine=AdaptiveGreetingEngine(memory_manager=mgr),
        session=session,
        config={"startup": {"warmup_max_tokens": 8, "dynamic_greeting_enabled": False}},
        project_root=PROJECT_ROOT,
        gpu_probe=lambda: (6144.0, 2200.0, 3800.0),
    )
    sm._run_pipeline(attempt_no=1)

    res = sm.last_result
    assert res is not None and res.success is True
    assert res.model_id == PRODUCTION_QWEN_MODEL_ID
    assert engine.active_model_id == PRODUCTION_QWEN_MODEL_ID
    assert res.fallback_notice is not None and "Qwen3.5-4B" in res.fallback_notice
    assert all(GEMMA4_FULL_VRAM_MODEL_ID not in p.launch_args for p in spawned)
    assert any(PRODUCTION_QWEN_MODEL_ID in p.launch_args for p in spawned)
