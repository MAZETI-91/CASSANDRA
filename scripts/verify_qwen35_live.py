"""Repeatable local hardware & PySide6 GUI verification harness for Qwen3.5-4B (llama.cpp).

Runs against an isolated temporary SQLite database (NEVER modifies ``data/cassandra.db``).
Tests:
1. GGUF header metadata (``general.architecture == 'qwen35'``), file size, and SHA-256.
2. ``llama-server.exe --version`` and actual launch args.
3. ModelMonitoringDialog selection UI & availability display for sole model ``qwen35-4b-q4-k-m``.
4. Real ``llama-server`` startup on RTX 3050 6 GB (measuring RAM/VRAM before & after,
   actual GPU offloaded layers, load duration).
5. Live 10-turn Indonesian PySide6 GUI session (``ChatPanel`` +
   ``ChatSessionController`` + ``_PythonWorkerThread``), including:
   - Deterministic personal fact recall (name/institution) AND LLM-grounded memory retrieval.
   - Adaptive greeting.
   - Simulated inference error recovery in the live GUI session.
6. Live mock tool-call round-trip through ``InferenceEngine`` + ``ToolOrchestrator``
   (Qwen3.5 -> Python policy validation -> mock tool execution -> Qwen3.5 synthesis).
7. Cancellation, unload/reload, clean shutdown (verifying VRAM returns to baseline and
   process exits cleanly).
8. Privacy audit confirming ZERO raw user/memory/assistant text in ``inference_logs``.

Usage:
    python scripts/verify_qwen35_live.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.backends.llama_cpp_backend import (
    LlamaCppBackend,
    measure_llama_memory_snapshot,
)
from core.gguf_inspector import inspect_gguf_metadata
from core.inference import (
    InferenceCancelledError,
    InferenceEngine,
    InferenceResult,
)
from core.model_loader import ModelLoader
from core.model_monitor import ModelMonitor
from core.model_registry import ModelRegistry, resolve_adapter_availability
from core.tool_orchestrator import ToolDefinition, ToolOrchestrator, ToolPolicy
from desktop.main import ChatSessionController, load_app_config
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.monitoring_dialog import ModelMonitoringDialog

TEN_TURN_MESSAGES: tuple[str, ...] = (
    "Halo, apa kabar?",
    "Aku sedang merasa sedikit lelah hari ini.",
    "Sepertinya banyak tugas kuliah yang harus aku selesaikan.",
    "Aku bingung harus mulai dari mana.",
    "Menurutmu apa langkah kecil yang bisa aku lakukan?",
    "Sebutin siapa namaku dan di mana aku kuliah?",
    "Bantu aku atur waktu belajar untuk jurusanku di kampus supaya tidak keteteran.",
    "Aku juga sedang mengerjakan proyek pribadi.",
    "Terima kasih, aku akan mencoba.",
    "Bisa rangkum singkat percakapan kita hari ini?",
)


def _wait_for(cond: Any, qapp: QApplication, timeout_s: float = 120.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return bool(cond())


def main() -> int:
    report: dict[str, Any] = {
        "project_root": str(PROJECT_ROOT),
        "baseline_memory": {},
        "gguf_verification": {},
        "ui_selection_check": {},
        "llama_server_launch": {},
        "gui_10_turn_test": {"executed": False},
        "tool_round_trip_test": {"executed": False},
        "lifecycle_and_recovery_test": {},
        "privacy_audit": {},
        "blockers": [],
    }

    config = load_app_config(PROJECT_ROOT / "configs" / "app_config.json")
    baseline_mem = measure_llama_memory_snapshot()
    report["baseline_memory"] = {
        "ram_total_mb": baseline_mem.ram_total_mb,
        "ram_available_mb": baseline_mem.ram_available_mb,
        "ram_used_mb": baseline_mem.ram_used_mb,
        "vram_total_mb": baseline_mem.vram_total_mb,
        "vram_used_mb": baseline_mem.vram_allocated_mb,
        "vram_free_mb": baseline_mem.vram_free_mb,
    }

    gguf_path = PROJECT_ROOT / config["llama_cpp"]["model_path"]
    meta = inspect_gguf_metadata(gguf_path, compute_sha256=True)
    report["gguf_verification"] = {
        "path": str(meta.path),
        "size_bytes": meta.file_size_bytes,
        "size_mib": round(meta.file_size_bytes / 1048576.0, 2),
        "architecture": meta.architecture,
        "block_count": meta.block_count,
        "native_context_length": meta.context_length,
        "file_type": meta.file_type,
        "has_chat_template": meta.has_chat_template,
        "sha256": meta.sha256,
    }

    qapp = QApplication.instance() or QApplication(sys.argv[:1])

    with tempfile.TemporaryDirectory(prefix="cassandra_qwen35_live_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "cassandra_test.db"

        ExperienceStore(db_path=db_path)
        registry = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
        registry.sync_from_config(config, prune_unlisted=True)
        monitor = ModelMonitor(
            db_path=db_path,
            privacy_mode=True,
            default_export_dir=tmp_path / "mon_exports",
            registry=registry,
        )

        # Seed isolated test personal memories (never touches real data/cassandra.db)
        mem_policy = MemoryPolicy(min_confidence=0.65)
        mem_mgr = MemoryManager(db_path=db_path, policy=mem_policy)
        mem_mgr.save_candidate(
            MemoryCandidate(
                category="profile",
                memory_key="profile.name",
                memory_value="Aris",
                confidence=0.95,
                source_utterance="Kenalin aku Aris",
            )
        )
        mem_mgr.save_candidate(
            MemoryCandidate(
                category="education",
                memory_key="education.institution",
                memory_value="UDINUS",
                confidence=0.92,
                source_utterance="Aku kuliah di UDINUS",
            )
        )
        mem_mgr.save_candidate(
            MemoryCandidate(
                category="education",
                memory_key="education.major",
                memory_value="Teknik Informatika",
                confidence=0.92,
                source_utterance="Program studi Teknik Informatika",
            )
        )
        mem_extractor = MemoryExtractor(manager=mem_mgr, policy=mem_policy)
        mem_retriever = MemoryRetriever(manager=mem_mgr, ranker=MemoryRanker())
        greeting_engine = AdaptiveGreetingEngine(memory_manager=mem_mgr)
        greeting = greeting_engine.generate_greeting(session_id="live-qwen35-check")

        qwen35_mv = registry.get_active_model()
        assert qwen35_mv is not None and qwen35_mv.model_id == "qwen35-4b-q4-k-m"
        assert registry.get_fallback_model(config) is None
        avail_ok, avail_note = resolve_adapter_availability(
            qwen35_mv, project_root=PROJECT_ROOT
        )

        # Build runtime components (Qwen3.5-4B via llama.cpp as sole primary model)
        loader = ModelLoader.from_config(config)
        llama_backend = LlamaCppBackend.from_app_config(config, project_root=PROJECT_ROOT)

        mock_tool_hits: list[dict[str, Any]] = []

        def _mock_campus_status(args: dict[str, Any]) -> dict[str, Any]:
            mock_tool_hits.append(dict(args))
            return {
                "campus": args.get("campus", "UDINUS"),
                "library_open": True,
                "closing_time": "20:00 WIB",
                "study_rooms_available": 4,
            }

        tool_orch = ToolOrchestrator(
            tools=[
                ToolDefinition(
                    name="get_campus_library_status",
                    description="Cek status buka perpustakaan kampus dan jumlah ruang belajar tersedia.",
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "campus": {
                                "type": "string",
                                "description": "Nama kampus, misalnya UDINUS",
                            }
                        },
                        "required": ["campus"],
                        "additionalProperties": False,
                    },
                    handler=_mock_campus_status,
                )
            ],
            policy=ToolPolicy(
                allowed_tool_names=("get_campus_library_status",),
                max_rounds=3,
                allow_parallel_tool_calls=False,
            ),
        )

        engine = InferenceEngine.from_config(
            model_loader=loader,
            config=config,
            monitor=monitor,
            memory_retriever=mem_retriever,
            llama_backend=llama_backend,
            registry=registry,
            fallback_version=None,
            tool_orchestrator=tool_orch,
        )
        engine.configure_active_version(qwen35_mv)

        # 1. Verify UI ModelMonitoringDialog & ChatPanel show ONLY Qwen3.5-4B
        panel = ChatPanel()
        controller = ChatSessionController(
            chat_panel=panel,
            engine=engine,
            registry=registry,
            config=config,
            memory_extractor=mem_extractor,
        )
        dlg = ModelMonitoringDialog(
            monitor=monitor,
            registry=registry,
            model_loader=loader,
            engine=engine,
            on_switch_requested=controller.request_switch_model,
            on_unload_requested=controller.request_unload,
        )
        selector_ids = [
            dlg._model_selector.itemData(i)
            for i in range(dlg._model_selector.count())
        ]
        report["ui_selection_check"] = {
            "sole_model_qwen35_in_ui": selector_ids == ["qwen35-4b-q4-k-m"],
            "selector_model_ids": selector_ids,
            "chat_panel_footer_text": panel._footer_meta.text(),
            "zero_legacy_06b_in_footer": "0.6b" not in panel._footer_meta.text().lower(),
            "availability_ok": avail_ok,
            "availability_note": avail_note,
            "adaptive_greeting_ok": greeting.should_display and ("Aris" in greeting.message),
        }
        dlg.close()

        # 2. Preload Qwen3.5-4B Q4_K_M on RTX 3050 via llama-server
        planned_args = llama_backend.server_manager.build_launch_args()
        report["llama_server_launch"]["planned_launch_args"] = planned_args

        try:
            engine.load_active_model()
            load_ok = llama_backend.is_loaded
            load_err = None
        except Exception as exc:
            load_ok = False
            load_err = str(exc)

        after_load_mem = measure_llama_memory_snapshot()
        report["llama_server_launch"].update(
            {
                "load_success": load_ok,
                "active_model_id": engine.active_model_id,
                "active_backend": engine.active_backend_name,
                "error": load_err,
                "runtime_version": llama_backend.runtime_version,
                "offloaded_layers": llama_backend.server_manager.offloaded_layers,
                "total_layers": llama_backend.server_manager.total_layers,
                "gpu_log_evidence": [
                    ln
                    for ln in llama_backend.server_manager.recent_log_lines(250)
                    if any(
                        k in ln.lower()
                        for k in ("offload", "cuda0", "rtx 3050", "model buffer", "kv buffer")
                    )
                ][:12],
                "startup_ms": llama_backend.server_manager.last_startup_ms,
                "memory_after_load": {
                    "ram_available_mb": after_load_mem.ram_available_mb,
                    "ram_used_mb": after_load_mem.ram_used_mb,
                    "vram_used_mb": after_load_mem.vram_allocated_mb,
                    "vram_free_mb": after_load_mem.vram_free_mb,
                },
            }
        )

        if not load_ok:
            report["blockers"].append(load_err or "Failed to start llama-server")
            controller.shutdown(timeout_ms=5000, unload_model=True)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 2

        # 3. Live 10-turn Indonesian GUI conversation on Qwen3.5-4B Q4_K_M
        completed: list[InferenceResult] = []
        failed: list[str] = []
        controller.turn_completed.connect(completed.append)
        controller.turn_failed.connect(failed.append)

        turn_metrics: list[dict[str, Any]] = []
        for idx, msg in enumerate(TEN_TURN_MESSAGES, 1):
            before_n = len(completed)
            assert panel.submit_text(msg) is True
            ok = _wait_for(
                lambda target=before_n + 1: len(completed) >= target or len(failed) > 0,
                qapp,
                timeout_s=120.0,
            )
            if not ok or failed:
                report["blockers"].append(
                    f"Turn {idx} failed: {failed[-1] if failed else 'timeout'}"
                )
                break
            res = completed[-1]
            turn_metrics.append(
                {
                    "turn": idx,
                    "request_id": res.request_id,
                    "model_id": res.model_id,
                    "runtime_backend": res.runtime_backend,
                    "resolution_source": res.resolution_source,
                    "retrieved_memory_count": len(res.retrieved_memory_ids),
                    "prompt_tokens": res.prompt_tokens,
                    "generated_tokens": res.generated_tokens,
                    "latency_ms": res.latency_ms,
                    "tokens_per_second": res.tokens_per_second,
                    "peak_vram_mb": res.peak_vram_mb,
                    "reply_length_chars": len(res.response_text),
                    "has_think_leak": "<think>" in res.response_text.lower(),
                    "deterministic_identity_recall": (
                        ("aris" in res.response_text.lower() and "udinus" in res.response_text.lower())
                        if idx == 6
                        else None
                    ),
                    "llm_memory_grounded": (
                        (
                            res.used_model
                            and len(res.retrieved_memory_ids) > 0
                            and any(
                                kw in res.response_text.lower()
                                for kw in ("informatika", "udinus", "aris", "kuliah")
                            )
                        )
                        if idx == 7
                        else None
                    ),
                }
            )

        # 3b. Simulated inference error recovery in the same live GUI session
        orig_post = llama_backend._http_post

        def _sim_err_post(*_a: Any, **_k: Any):
            from core.backends.base_backend import BackendTimeoutError

            raise BackendTimeoutError("Simulasi timeout inference sementara")

        llama_backend._http_post = _sim_err_post  # type: ignore[method-assign]
        failed_before = len(failed)
        assert panel.submit_text("Tes simulasi error sementara.") is True
        err_caught = _wait_for(lambda: len(failed) > failed_before, qapp, timeout_s=15.0)
        llama_backend._http_post = orig_post  # type: ignore[method-assign]

        # Recovery turn immediately after simulated error
        done_before_rec = len(completed)
        assert panel.submit_text("Halo lagi, apa kamu masih siap mendengarkanku?") is True
        recovered_ok = _wait_for(
            lambda: len(completed) > done_before_rec, qapp, timeout_s=60.0
        )
        recovery_reply = completed[-1] if recovered_ok else None

        report["gui_10_turn_test"] = {
            "executed": True,
            "completed_turns": len(turn_metrics),
            "failed_count_during_10_turns": failed_before,
            "simulated_error_caught_cleanly": err_caught,
            "recovered_after_error": recovered_ok,
            "recovery_reply_len": len(recovery_reply.response_text) if recovery_reply else 0,
            "zero_think_tag_leaks": all(not t["has_think_leak"] for t in turn_metrics),
            "turns": turn_metrics,
        }

        # 4. Live mock tool-call round-trip through Python policy orchestrator
        engine.set_tool_calling_enabled(True)
        tool_res = engine.generate_reply(
            "Tolong cek menggunakan tool get_campus_library_status apakah perpustakaan kampus UDINUS buka hari ini dan tutup jam berapa?"
        )
        engine.set_tool_calling_enabled(False)
        report["tool_round_trip_test"] = {
            "executed": True,
            "tool_rounds": tool_res.tool_rounds,
            "tool_names_executed": list(tool_res.tool_names_executed),
            "python_handler_invoked_count": len(mock_tool_hits),
            "contains_tool_fact_20_00": "20:00" in tool_res.response_text,
            "latency_ms": tool_res.latency_ms,
        }

        # 5. Cancellation, unload/reload, clean shutdown, VRAM check
        cancel_ev = threading.Event()
        cancel_ev.set()
        cancel_ok = False
        try:
            engine.generate_reply("Tes pembatalan", cancel_event=cancel_ev)
        except InferenceCancelledError:
            cancel_ok = True

        engine.unload_active_model()
        after_unload_mem = measure_llama_memory_snapshot()
        server_stopped_after_unload = not llama_backend.server_manager.is_process_alive

        engine.load_active_model()
        reloaded_ok = llama_backend.is_loaded

        controller.shutdown(timeout_ms=8000, unload_model=True)
        after_shutdown_mem = measure_llama_memory_snapshot()

        report["lifecycle_and_recovery_test"] = {
            "cancel_ok": cancel_ok,
            "server_stopped_after_unload": server_stopped_after_unload,
            "reloaded_ok": reloaded_ok,
            "server_stopped_after_shutdown": not llama_backend.server_manager.is_process_alive,
            "vram_after_unload_mb": after_unload_mem.vram_allocated_mb,
            "vram_after_shutdown_mb": after_shutdown_mem.vram_allocated_mb,
        }

        # 6. Privacy audit of inference_logs
        conn = sqlite3.connect(str(db_path))
        dump = str(conn.execute("SELECT * FROM inference_logs").fetchall())
        log_count = conn.execute("SELECT COUNT(*) FROM inference_logs").fetchone()[0]
        conn.close()
        raw_leak = any(
            phrase in dump
            for phrase in ("Aris", "UDINUS", "lelah hari ini", "proyek pribadi", "perpustakaan")
        )
        report["privacy_audit"] = {
            "inference_log_rows": int(log_count),
            "zero_raw_content_leak": not raw_leak,
        }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not report["blockers"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
