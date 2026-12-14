"""Real 3-Process PySide6 Desktop GUI Narrative Continuity Evaluation (M5.3.4).

Runs THREE completely separate desktop OS processes sharing ONLY an isolated
temporary SQLite database (zero raw chat history carried across processes):
- Process 1 (Session A): Multi-turn synthetic story + explicit save -> verifies
  single consolidated narrative episode, key facts, chronology, and UI inspector.
- Process 2 (Session B + C): Fresh process -> continues story naturally, then
  introduces a meaningful new development -> verifies existing episode & thread
  evolve with preserved background + versioned revision.
- Process 3 (Session D): Fresh process -> recalls BOTH original historical context
  AND the latest development from Session C -> scores final response on 0-4 rubric.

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


def _run_process(*, session: str, db_path: Path, trace_path: Path, out_path: Path) -> int:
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

        def _done(res: object) -> None:
            captured.append(res)
            loop.quit()

        def _fail(err: str) -> None:
            captured.append(RuntimeError(err))
            loop.quit()

        controller.turn_completed.connect(_done)
        controller.turn_failed.connect(_fail)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(timeout_ms)
        QTimer.singleShot(25, lambda: chat_panel.submit_text(text))
        loop.exec()
        timer.stop()
        controller.turn_completed.disconnect(_done)
        controller.turn_failed.disconnect(_fail)
        if not captured:
            raise TimeoutError(f"Timed out on {text!r}")
        if isinstance(captured[0], Exception):
            raise captured[0]
        return captured[0]

    payload: dict[str, Any] = {
        "session": session,
        "pid": os.getpid(),
        "schema_version": mgr.get_memory_schema_version(),
        "rust_diagnostics": get_memory_backend_diagnostics(),
    }

    try:
        llama.load()
        if session == "A":
            r1 = submit_and_wait(
                "Aku akhir-akhir ini sering ragu sama kemampuan diriku sendiri saat memimpin proyek riset besar."
            )
            r2 = submit_and_wait(
                "Tolong simpan ya biar nanti kita bisa lanjut bahas lagi di sesi berikutnya."
            )
            flush = QEventLoop()
            QTimer.singleShot(350, flush.quit)
            flush.exec()

            eps = mgr.longitudinal.list_episodes(status="active")
            dlg = MemoryManagementDialog(mgr)
            dlg._episodes_table.selectRow(0)
            dlg._on_episode_selected()
            inspector = dlg._episodes_inspector.toPlainText()
            dlg.close()

            payload.update(
                {
                    "turn1_reply": r1.response_text,
                    "turn2_reply": r2.response_text,
                    "active_episodes_count": len(eps),
                    "episode_summary": eps[0].summary if eps else None,
                    "episode_background": eps[0].background_context if eps else None,
                    "episode_key_facts": list(eps[0].key_facts) if eps else [],
                    "inspector_preview": inspector,
                }
            )
        elif session == "BC":
            assert chat_panel.get_history() == []
            # Session B: continue story naturally
            rb = submit_and_wait("Aku mau lanjut cerita kemarin.")
            # Session C: introduce meaningful new development
            rc = submit_and_wait(
                "Ada perkembangan baru soal yang kemarin: aku sudah diskusi dengan pembimbing dan ruang lingkup proyeknya bisa dibagi bertahap."
            )
            flush = QEventLoop()
            QTimer.singleShot(350, flush.quit)
            flush.exec()

            eps = mgr.longitudinal.list_episodes(status="active")
            revs = mgr.longitudinal.list_episode_revisions(eps[0].episode_id) if eps else []
            payload.update(
                {
                    "session_b_reply": rb.response_text,
                    "session_b_latency_ms": rb.latency_ms,
                    "session_c_reply": rc.response_text,
                    "session_c_latency_ms": rc.latency_ms,
                    "active_episodes_count": len(eps),
                    "episode_background": eps[0].background_context if eps else None,
                    "episode_latest_development": eps[0].latest_development if eps else None,
                    "chronology_len": len(eps[0].chronology) if eps else 0,
                    "revisions_count": len(revs),
                }
            )
        else:
            # Session D: Brand-new OS process after Session C development!
            assert chat_panel.get_history() == []
            rd = submit_and_wait(
                "Kita lanjut pembahasan sebelumnya, ingat nggak perkembangan terakhir proyek dan keraguanku?"
            )
            payload.update(
                {
                    "session_d_reply": rd.response_text,
                    "session_d_latency_ms": rd.latency_ms,
                }
            )
    finally:
        controller.shutdown()
        llama.unload()
        app.processEvents()

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def _score_rubric(res_a: dict[str, Any], res_bc: dict[str, Any], res_d: dict[str, Any]) -> dict[str, int]:
    """Compute transparent 0-4 rubric scores for narrative fidelity."""
    d_low = res_d["session_d_reply"].lower()
    b_low = res_bc["session_b_reply"].lower()

    # 1. Fact preservation (0-4): recalls both original self-doubt/project AND new pembimbing/bertahap update
    fact_hits = sum(
        1
        for kw in ("ragu", "proyek", "pembimbing", "bertahap")
        if kw in d_low or (kw == "ragu" and "keraguan" in d_low)
    )
    fact_score = min(4, fact_hits)

    # 2. Chronological accuracy (0-4): background preserved + latest_development updated + chronology >= 2 + revisions >= 2
    chrono_score = (
        (1 if res_bc.get("episode_background") else 0)
        + (1 if res_bc.get("episode_latest_development") else 0)
        + (1 if res_bc.get("chronology_len", 0) >= 2 else 0)
        + (1 if res_bc.get("revisions_count", 0) >= 2 else 0)
    )

    # 3. Context relevance (0-4)
    rel_score = 4 if (any(k in b_low for k in ("ragu", "keraguan", "proyek")) and any(k in d_low for k in ("pembimbing", "bertahap", "proyek"))) else 2

    # 4. Continuity with previous discussion (0-4)
    cont_score = 4 if (res_a.get("active_episodes_count") == 1 and res_bc.get("active_episodes_count") == 1 and fact_hits >= 3) else 2

    # 5. Unsupported inference (4 = zero hallucinated timeline/perspective/diagnosis, subtract for violations)
    inf_score = 4
    for bad in ("kemampuan diriku", "sejak lama", "beberapa bulan", "diagnosis", "gangguan mental"):
        if bad in b_low or bad in d_low:
            inf_score = max(0, inf_score - 1)

    # 6. Naturalness of follow-up (0-4)
    nat_score = 4 if ("?" in res_d["session_d_reply"] and len(res_d["session_d_reply"]) >= 40) else 3

    return {
        "fact_preservation": fact_score,
        "chronological_accuracy": chrono_score,
        "context_relevance": rel_score,
        "continuity_with_previous_discussion": cont_score,
        "unsupported_inference_freedom": inf_score,
        "naturalness_of_followup": nat_score,
    }


def _orchestrate() -> int:
    with tempfile.TemporaryDirectory(prefix="cassandra_m534_live_") as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "m534_desktop.db"
        trace_path = tmp / "m534_trace.jsonl"
        out_a = tmp / "a.json"
        out_bc = tmp / "bc.json"
        out_d = tmp / "d.json"

        for sess, out_p in (("A", out_a), ("BC", out_bc), ("D", out_d)):
            print(f"=== Launching REAL Desktop Process (Session {sess}) ===")
            p = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--session",
                    sess,
                    "--db-path",
                    str(db_path),
                    "--trace-path",
                    str(trace_path),
                    "--out",
                    str(out_p),
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=180,
            )
            if p.returncode != 0:
                print(f"SESSION {sess} STDERR:\n", p.stderr)
                return p.returncode

        res_a = json.loads(out_a.read_text(encoding="utf-8"))
        res_bc = json.loads(out_bc.read_text(encoding="utf-8"))
        res_d = json.loads(out_d.read_text(encoding="utf-8"))
        traces = [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if trace_path.exists() else []

        rubric = _score_rubric(res_a, res_bc, res_d)
        checks = {
            "three_distinct_os_processes": len({res_a["pid"], res_bc["pid"], res_d["pid"]}) == 3,
            "single_consolidated_episode": res_a["active_episodes_count"] == 1 and res_bc["active_episodes_count"] == 1,
            "background_preserved_and_development_appended": bool(
                res_bc.get("episode_background") and res_bc.get("episode_latest_development")
            ),
            "revisions_recorded": res_bc.get("revisions_count", 0) >= 2,
            "session_d_recalls_both_history_and_development": rubric["fact_preservation"] >= 3,
            "zero_unsupported_inference": rubric["unsupported_inference_freedom"] == 4,
            "rust_backend_active": res_d["rust_diagnostics"].get("active_backend") == "rust",
        }

        summary = {
            "session_a": res_a,
            "session_bc": res_bc,
            "session_d": res_d,
            "rubric_0_to_4": rubric,
            "checks": checks,
            "trace_count": len(traces),
        }
        artifact = PROJECT_ROOT / "data" / "evaluations" / "m534_narrative_desktop_live_results.json"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if all(checks.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", choices=("A", "BC", "D"), default="")
    parser.add_argument("--db-path", type=str, default="")
    parser.add_argument("--trace-path", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    if args.session:
        return _run_process(
            session=args.session,
            db_path=Path(args.db_path),
            trace_path=Path(args.trace_path),
            out_path=Path(args.out),
        )
    return _orchestrate()


if __name__ == "__main__":
    raise SystemExit(main())
