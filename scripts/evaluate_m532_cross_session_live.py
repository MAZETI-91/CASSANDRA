"""Live Qwen3.5-2B CUDA Cross-Session Episodic Recall Evaluation (M5.3.2).

Simulates two completely separate application sessions (Session A & Session B)
sharing ONLY an isolated temporary SQLite database (zero Session A raw chat
history injected into Session B!). Never touches production ``data/cassandra.db``.

Requires local llama-server.exe + Qwen3.5-2B Q4_K_M on RTX 3050.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.backends.llama_cpp_backend import LlamaCppBackend
from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
from core.inference import InferenceEngine
from core.model_loader import ModelLoader
from core.model_registry import ModelRegistry
from core.rust_memory_backend import get_memory_backend_diagnostics


def _load_config() -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / "configs" / "app_config.json").read_text(encoding="utf-8"))


def main() -> int:
    cfg = _load_config()
    lcfg = cfg["llama_cpp"]
    rust_diag = get_memory_backend_diagnostics()
    print("Rust backend diagnostics:", json.dumps(rust_diag, indent=2))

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

    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rust_diagnostics": rust_diag,
        "session_a": {},
        "session_b": {},
        "checks": {},
    }

    try:
        llama.load()
        with tempfile.TemporaryDirectory(prefix="cassandra_m532_live_") as tmpdir:
            db_path = Path(tmpdir) / "m532_live_eval.db"

            # ==========================================================
            # SESSION A: User shares self-doubt story & explicitly saves
            # ==========================================================
            mgr_a = MemoryManager(db_path=db_path)
            ret_a = MemoryRetriever(mgr_a, top_k=4, max_context_tokens=320)
            reg_a = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
            reg_a.sync_from_config(cfg)
            loader_a = ModelLoader(model_id="qwen35-2b-q4-k-m", project_root=PROJECT_ROOT)
            engine_a = InferenceEngine.from_config(
                loader_a,
                config=cfg,
                registry=reg_a,
                llama_backend=llama,
                memory_retriever=ret_a,
            )

            hist_a: list[dict[str, str]] = []
            turn1 = "Aku sebenarnya sering ragu sama kemampuan diriku sendiri akhir-akhir ini."
            res_a1 = engine_a.generate_reply(turn1, history=hist_a)
            hist_a.append({"role": "user", "content": turn1})
            hist_a.append({"role": "assistant", "content": res_a1.response_text})

            turn2 = "Tolong simpan cerita penting ini agar bisa kita lanjutkan di sesi berikutnya."
            res_a2 = engine_a.generate_reply(turn2, history=hist_a)
            hist_a.append({"role": "user", "content": turn2})
            hist_a.append({"role": "assistant", "content": res_a2.response_text})

            saved_eps = mgr_a.longitudinal.list_episodes(status="active")
            saved_ths = mgr_a.longitudinal.list_threads(status="ongoing")
            write_evs = mgr_a.list_write_events(limit=5)

            results["session_a"] = {
                "turn1_user": turn1,
                "turn1_reply": res_a1.response_text,
                "turn2_user": turn2,
                "turn2_reply": res_a2.response_text,
                "episodes_committed": len(saved_eps),
                "episode_topic": saved_eps[0].topic if saved_eps else None,
                "episode_summary": saved_eps[0].summary if saved_eps else None,
                "threads_ongoing": len(saved_ths),
                "thread_title": saved_ths[0].title if saved_ths else None,
                "latest_write_state": write_evs[0]["state"] if write_evs else None,
                "latest_state_history": write_evs[0]["state_history"] if write_evs else [],
            }

            # ==========================================================
            # SESSION B: Brand new MemoryManager/Retriever/Engine,
            # ZERO Session A raw conversation history!
            # ==========================================================
            mgr_b = MemoryManager(db_path=db_path)
            ret_b = MemoryRetriever(mgr_b, top_k=4, max_context_tokens=320)
            reg_b = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
            reg_b.sync_from_config(cfg)
            loader_b = ModelLoader(model_id="qwen35-2b-q4-k-m", project_root=PROJECT_ROOT)
            engine_b = InferenceEngine.from_config(
                loader_b,
                config=cfg,
                registry=reg_b,
                llama_backend=llama,
                memory_retriever=ret_b,
            )

            greeting_b = AdaptiveGreetingEngine(mgr_b).generate_dynamic_llm_greeting(
                llama,
                session_id="eval_session_b",
                now_utc=datetime(2026, 12, 12, 9, 0, 0, tzinfo=timezone.utc),
            )

            turn_b1 = "Aku mau lanjut cerita yang kemarin."
            res_b1 = engine_b.generate_reply(turn_b1, history=[])

            turn_b2 = "Ingat nggak soal keraguanku?"
            res_b2 = engine_b.generate_reply(
                turn_b2,
                history=[
                    {"role": "user", "content": turn_b1},
                    {"role": "assistant", "content": res_b1.response_text},
                ],
            )

            results["session_b"] = {
                "opening_greeting": greeting_b.message,
                "turn1_user": turn_b1,
                "turn1_reply": res_b1.response_text,
                "turn1_latency_ms": res_b1.latency_ms,
                "turn2_user": turn_b2,
                "turn2_reply": res_b2.response_text,
                "turn2_latency_ms": res_b2.latency_ms,
            }

            b1_low = res_b1.response_text.lower()
            b2_low = res_b2.response_text.lower()
            results["checks"] = {
                "session_a_episode_committed": len(saved_eps) == 1,
                "session_a_thread_created": len(saved_ths) == 1,
                "session_a_write_state_committed": bool(write_evs and write_evs[0]["state"] == "committed"),
                "session_b_recalled_without_history": any(
                    kw in b1_low for kw in ("ragu", "keraguan", "kemampuan", "diri")
                ),
                "session_b_morphological_recall": any(
                    kw in b2_low for kw in ("ragu", "keraguan", "kemampuan", "diri")
                ),
                "rust_backend_active": rust_diag.get("active_backend") == "rust",
            }
    finally:
        llama.unload()

    out_path = PROJECT_ROOT / "data" / "evaluations" / "m532_cross_session_live_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved live evaluation results to {out_path}")
    return 0 if all(results["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
