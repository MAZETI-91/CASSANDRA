"""Real 2-Process PySide6 Desktop GUI Cross-Session Forensic Test (M5.3.3).

Launches TWO completely separate OS processes (Session A and Session B) using
the actual PySide6 GUI (`ChatPanel`, `ChatSessionController`, `InferenceWorker`,
`MemoryManagementDialog`) and live `Qwen3.5-2B Q4_K_M` via `llama.cpp` CUDA,
sharing ONLY an isolated temporary SQLite database.

Never touches production ``data/cassandra.db``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _run_session_process(
    *,
    session: str,
    db_path: Path,
    trace_path: Path,
    out_path: Path,
) -> int:
    os.environ["CASSANDRA_MEMORY_TRACE_PATH"] = str(trace_path)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from continual_learning.memory.memory_extractor import MemoryExtractor
    from continual_learning.memory.memory_manager import MemoryManager
    from continual_learning.memory.memory_retriever import MemoryRetriever
    from core.backends.llama_cpp_backend import LlamaCppBackend
    from core.inference import InferenceEngine, InferenceResult
    from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
    from core.model_loader import ModelLoader
    from core.model_registry import ModelRegistry
    from core.rust_memory_backend import get_memory_backend_diagnostics
    from desktop.main import ChatSessionController
    from desktop.ui.chat_panel import ChatPanel
    from desktop.ui.memory_dialog import MemoryManagementDialog

    cfg = json.loads((PROJECT_ROOT / "configs" / "app_config.json").read_text(encoding="utf-8"))
    lcfg = cfg["llama_cpp"]

    app = QApplication.instance() or QApplication([])

    server_mgr = LlamaServerManager(
        LlamaServerConfig(
            binary_path=lcfg["binary_path"],
            model_path=lcfg["model_path"],
            model_alias=lcfg["model_alias"],
            host=lcfg["host"],
            port=int(lcfg["port"]),
            n_gpu_layers=int(lcfg["n_gpu_layers"]),
            context_length=int(lcfg["context_length"]),
            parallel_slots=int(lcfg["parallel_slots"]),
            jinja=bool(lcfg["jinja"]),
            reasoning_mode=str(lcfg["reasoning_mode"]),
            reasoning_format=str(lcfg["reasoning_format"]),
            spec_type=str(lcfg["spec_type"]),
            cache_ram_mib=int(lcfg["cache_ram_mib"]),
            flash_attn=str(lcfg["flash_attn"]),
            no_webui=bool(lcfg["no_webui"]),
            no_mmproj=bool(lcfg["no_mmproj"]),
            startup_timeout_s=float(lcfg["startup_timeout_s"]),
            shutdown_timeout_s=float(lcfg["shutdown_timeout_s"]),
        ),
        project_root=PROJECT_ROOT,
    )
    llama = LlamaCppBackend(
        server_manager=server_mgr,
        request_timeout_s=float(lcfg["request_timeout_s"]),
    )

    mgr = MemoryManager(db_path=db_path)
    retriever = MemoryRetriever(mgr, top_k=4, max_context_tokens=320)
    extractor = MemoryExtractor(mgr)
    registry = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
    registry.sync_from_config(cfg)
    loader = ModelLoader(model_id="qwen35-2b-q4-k-m", project_root=PROJECT_ROOT)
    engine = InferenceEngine.from_config(
        loader,
        config=cfg,
        registry=registry,
        llama_backend=llama,
        memory_retriever=retriever,
    )

    chat_panel = ChatPanel()
    chat_panel.set_startup_ready(True)
    controller = ChatSessionController(
        chat_panel=chat_panel,
        engine=engine,
        registry=registry,
        config=cfg,
        memory_extractor=extractor,
    )

    def submit_and_wait(text: str, timeout_ms: int = 90_000) -> InferenceResult:
        loop = QEventLoop()
        captured: list[Any] = []

        def _on_done(res: object) -> None:
            captured.append(res)
            loop.quit()

        def _on_fail(err: str) -> None:
            captured.append(RuntimeError(err))
            loop.quit()

        controller.turn_completed.connect(_on_done)
        controller.turn_failed.connect(_on_fail)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(timeout_ms)
        QTimer.singleShot(25, lambda: chat_panel.submit_text(text))
        loop.exec()
        timer.stop()
        controller.turn_completed.disconnect(_on_done)
        controller.turn_failed.disconnect(_on_fail)

        if not captured:
            raise TimeoutError(f"Desktop turn timed out for: {text!r}")
        if isinstance(captured[0], Exception):
            raise captured[0]
        return captured[0]

    payload: dict[str, Any] = {
        "session": session,
        "pid": os.getpid(),
        "resolved_db_path": str(mgr.db_path.resolve()),
        "schema_version": mgr.get_memory_schema_version(),
        "rust_diagnostics": get_memory_backend_diagnostics(),
    }

    try:
        llama.load()
        if session == "A":
            t1 = "Aku akhir-akhir ini sering ragu sama kemampuan diriku sendiri saat menghadapi proyek besar."
            r1 = submit_and_wait(t1)

            # Natural Indonesian multi-turn save phrasing that M5.3.2 previously missed!
            t2 = "Nah itu tadi yang bikin aku kepikiran terus, tolong simpan ya biar nanti kita bisa lanjut bahas lagi."
            r2 = submit_and_wait(t2)

            # Give the FIFO worker a brief beat to flush any queued post-turn extraction
            flush_loop = QEventLoop()
            QTimer.singleShot(350, flush_loop.quit)
            flush_loop.exec()

            # Open actual MemoryManagementDialog and verify UI tables directly!
            dlg = MemoryManagementDialog(mgr)
            ui_ep_count = dlg._episodes_table.rowCount()
            ui_ep_topic = dlg._episodes_table.item(0, 1).text() if ui_ep_count > 0 else None
            ui_ep_summary = dlg._episodes_table.item(0, 2).text() if ui_ep_count > 0 else None
            ui_ep_thread = dlg._episodes_table.item(0, 4).text() if ui_ep_count > 0 else None
            ui_ep_persist = dlg._episodes_table.item(0, 6).text() if ui_ep_count > 0 else None
            ui_write_rows = dlg._write_events_table.rowCount()
            ui_threads_count = dlg._threads_table.rowCount()
            dlg_db_path = str(dlg._manager.db_path.resolve())
            dlg.close()

            payload.update(
                {
                    "turn1_reply": r1.response_text,
                    "turn2_reply": r2.response_text,
                    "dialog_db_path": dlg_db_path,
                    "db_paths_match": dlg_db_path == str(mgr.db_path.resolve()),
                    "ui_episodes_count": ui_ep_count,
                    "ui_episode_topic": ui_ep_topic,
                    "ui_episode_summary": ui_ep_summary,
                    "ui_episode_linked_thread": ui_ep_thread,
                    "ui_episode_persistence_status": ui_ep_persist,
                    "ui_threads_count": ui_threads_count,
                    "ui_write_events_count": ui_write_rows,
                }
            )
        else:
            # Session B: Brand-new OS process, ZERO Session A chat history!
            assert chat_panel.get_history() == []
            t1 = "Aku mau lanjut cerita yang kemarin."
            r1 = submit_and_wait(t1)

            t2 = "Ingat nggak soal keraguanku?"
            r2 = submit_and_wait(t2)

            payload.update(
                {
                    "initial_history_len": 0,
                    "turn1_reply": r1.response_text,
                    "turn1_latency_ms": r1.latency_ms,
                    "turn2_reply": r2.response_text,
                    "turn2_latency_ms": r2.latency_ms,
                }
            )
    finally:
        controller.shutdown()
        llama.unload()
        app.processEvents()

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def _orchestrate() -> int:
    with tempfile.TemporaryDirectory(prefix="cassandra_m533_e2e_") as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "desktop_e2e.db"
        trace_path = tmp / "memory_forensic_trace.jsonl"
        out_a = tmp / "session_a.json"
        out_b = tmp / "session_b.json"

        print("=== Launching REAL Desktop Process 1 (Session A) ===")
        proc_a = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--session",
                "A",
                "--db-path",
                str(db_path),
                "--trace-path",
                str(trace_path),
                "--out",
                str(out_a),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc_a.returncode != 0:
            print("SESSION A STDERR:\n", proc_a.stderr)
            print("SESSION A STDOUT:\n", proc_a.stdout)
            return proc_a.returncode

        print("=== Process 1 Exited Cleanly. Launching REAL Desktop Process 2 (Session B) ===")
        proc_b = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--session",
                "B",
                "--db-path",
                str(db_path),
                "--trace-path",
                str(trace_path),
                "--out",
                str(out_b),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc_b.returncode != 0:
            print("SESSION B STDERR:\n", proc_b.stderr)
            print("SESSION B STDOUT:\n", proc_b.stdout)
            return proc_b.returncode

        res_a = json.loads(out_a.read_text(encoding="utf-8"))
        res_b = json.loads(out_b.read_text(encoding="utf-8"))
        traces = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if trace_path.exists() else []

        b1_low = res_b["turn1_reply"].lower()
        b2_low = res_b["turn2_reply"].lower()
        checks = {
            "distinct_os_processes": res_a["pid"] != res_b["pid"],
            "db_paths_identical": res_a["db_paths_match"] and (res_a["resolved_db_path"] == res_b["resolved_db_path"]),
            "session_a_ui_shows_committed_episode": res_a["ui_episodes_count"] >= 1 and res_a["ui_episode_persistence_status"] == "committed",
            "session_a_ui_shows_linked_thread": bool(res_a["ui_episode_linked_thread"] and res_a["ui_episode_linked_thread"] != "-"),
            "session_a_perspective_normalized": "pengguna" in (res_a["ui_episode_summary"] or "").lower() and "diriku" not in (res_a["ui_episode_summary"] or "").lower(),
            "session_b_retrieved_episode_injected": any(
                t["stage"] == "retrieve" and t.get("episode_context_injected") is True for t in traces
            ),
            "session_b_recalled_story_accurately": any(
                kw in b1_low for kw in ("ragu", "keraguan", "kemampuan", "proyek")
            ),
            "session_b_no_perspective_confusion": "kemampuan diriku" not in b1_low and "kemampuan diriku" not in b2_low,
            "rust_backend_active": res_a["rust_diagnostics"].get("active_backend") == "rust" and res_b["rust_diagnostics"].get("active_backend") == "rust",
        }

        summary = {
            "session_a": res_a,
            "session_b": res_b,
            "forensic_traces": traces,
            "checks": checks,
        }
        artifact = PROJECT_ROOT / "data" / "evaluations" / "m533_desktop_e2e_forensic_results.json"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved real 2-process desktop forensic results to {artifact}")
        return 0 if all(checks.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", choices=("A", "B"), default="")
    parser.add_argument("--db-path", type=str, default="")
    parser.add_argument("--trace-path", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    if args.session:
        return _run_session_process(
            session=args.session,
            db_path=Path(args.db_path),
            trace_path=Path(args.trace_path),
            out_path=Path(args.out),
        )
    return _orchestrate()


if __name__ == "__main__":
    raise SystemExit(main())
