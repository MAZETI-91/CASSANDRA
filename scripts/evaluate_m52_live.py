"""Live Qwen3.5-2B Q4_K_M (llama.cpp CUDA RTX 3050) evaluation for CASSANDRA M5.2.

Measures:
1. Real BEFORE (lazy cold-start) vs AFTER (M5.2 preloaded + warmed-up) first-message latency.
2. Real 8-stage startup duration, GPU layer offload, RAM/VRAM usage, and warm-up timing.
3. Live dynamic Qwen3.5-2B opening greetings across 4 user/privacy states.
4. Live multi-session longitudinal memory recall (full vs preferred name, partner alias,
   cross-session 'Din'/'dia' recall, partner->ex_partner transition, same-name Rina
   disambiguation, casual vs explicit DPAPI-encrypted address protection).

STRICT PRIVACY:
- Runs exclusively against a temporary isolated SQLite DB under a temp directory.
- Uses synthetic identities ('Bagus Pratama Putra', 'Dina', 'Rina').
- NEVER reads, writes, or modifies the user's real ``data/cassandra.db``.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import QCoreApplication

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.backends.llama_cpp_backend import LlamaCppBackend, measure_llama_memory_snapshot
from core.inference import InferenceEngine
from core.model_loader import get_shared_model_loader
from core.startup_manager import StartupManager, StartupResult
from desktop.main import load_app_config


def _run_startup_sync(startup_mgr: StartupManager, timeout_s: float = 120.0) -> StartupResult:
    """Run StartupManager on its background Python thread and wait cleanly via threading.Event."""
    done = threading.Event()
    box: dict[str, Any] = {}

    def _ok(res: object) -> None:
        box["result"] = res
        done.set()

    def _fail(msg: str, cat: str, diag: str) -> None:
        box["error"] = (msg, cat, diag)
        done.set()

    startup_mgr.startup_succeeded.connect(_ok)
    startup_mgr.startup_failed.connect(_fail)
    startup_mgr.start()

    deadline = time.monotonic() + timeout_s
    app = QCoreApplication.instance()
    while not done.is_set() and time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        time.sleep(0.02)
    if app is not None:
        app.processEvents()

    if "error" in box:
        msg, cat, diag = box["error"]
        raise RuntimeError(f"Startup failed ({cat}): {msg}\n{diag}")
    if "result" not in box:
        raise TimeoutError("StartupManager did not finish within timeout.")
    return box["result"]


def main() -> int:
    app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
    _ = app
    config = load_app_config()
    results: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": config["model"]["model_id"],
        "runtime_backend": config["model"]["runtime_backend"],
    }

    with tempfile.TemporaryDirectory(prefix="cassandra_m52_live_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_bench = tmp_path / "bench.db"

        mem_policy = MemoryPolicy(min_confidence=0.65)
        mem_mgr = MemoryManager(db_path=db_bench, policy=mem_policy)
        mem_ret = MemoryRetriever(manager=mem_mgr, ranker=MemoryRanker(), top_k=4, max_context_tokens=320)
        mem_ext = MemoryExtractor(manager=mem_mgr, policy=mem_policy)

        model_loader = get_shared_model_loader(config)
        llama_backend = LlamaCppBackend.from_app_config(config, project_root=PROJECT_ROOT)
        engine = InferenceEngine.from_config(
            model_loader=model_loader,
            config=config,
            monitor=None,
            memory_retriever=mem_ret,
            llama_backend=llama_backend,
        )

        try:
            # ==============================================================
            # 1. BEFORE BASELINE: Lazy Cold-Start First-Message Latency
            # ==============================================================
            print("=== [1/4] Measuring BEFORE (Lazy Cold-Start) First-Message Latency ===")
            first_msg = "Halo CASSANDRA, gimana kabarmu hari ini?"
            assert not engine.is_model_loaded
            t0 = time.perf_counter()
            lazy_res = engine.generate_reply(first_msg, history=[])
            before_total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(
                f"BEFORE lazy first-message wall-clock: {before_total_ms:.1f} ms "
                f"(gen_only={lazy_res.latency_ms:.1f} ms, tok={lazy_res.generated_tokens}, "
                f"tps={lazy_res.tokens_per_second})"
            )
            print(f"BEFORE reply: {lazy_res.response_text}")
            results["before_lazy_baseline"] = {
                "first_message_wall_ms": before_total_ms,
                "generation_only_ms": lazy_res.latency_ms,
                "generated_tokens": lazy_res.generated_tokens,
                "tokens_per_second": lazy_res.tokens_per_second,
                "reply": lazy_res.response_text,
            }

            # Stop llama-server cleanly so AFTER benchmark starts from genuine cold state
            engine.unload_active_model()
            time.sleep(0.6)
            assert not llama_backend.server_manager.is_process_alive

            # ==============================================================
            # 2. AFTER M5.2: Real 8-Stage Preload + Warm-up + Fast First Message
            # ==============================================================
            print("\n=== [2/4] Measuring AFTER (M5.2 8-Stage Preload + Warm-up) ===")
            greeter = AdaptiveGreetingEngine(memory_manager=mem_mgr)
            startup_mgr = StartupManager(
                engine=engine,
                memory_manager=mem_mgr,
                greeting_engine=greeter,
                session_id="live-eval-startup-1",
                config=config,
                project_root=PROJECT_ROOT,
            )
            startup_res = _run_startup_sync(startup_mgr)
            mem_snap = measure_llama_memory_snapshot()

            # Measure immediate first message on preloaded & warmed model
            t1 = time.perf_counter()
            preloaded_res = engine.generate_reply(first_msg, history=[])
            after_first_msg_ms = round((time.perf_counter() - t1) * 1000.0, 1)

            reduction_ms = round(before_total_ms - after_first_msg_ms, 1)
            reduction_pct = round((reduction_ms / before_total_ms) * 100.0, 1) if before_total_ms > 0 else 0.0

            print(
                f"M5.2 total startup duration: {startup_res.total_startup_ms:.1f} ms "
                f"(warmup={startup_res.warmup_latency_ms:.1f} ms, "
                f"offload={startup_res.offloaded_layers}/{startup_res.total_layers})"
            )
            print(f"Stage timings (ms): {startup_res.stage_timings_ms}")
            print(
                f"AFTER preloaded first-message wall-clock: {after_first_msg_ms:.1f} ms "
                f"(speedup: -{reduction_ms:.1f} ms / -{reduction_pct:.1f}%)"
            )
            print(f"AFTER reply: {preloaded_res.response_text}")
            print(
                f"Memory snapshot: VRAM used={mem_snap.vram_allocated_mb} MiB / "
                f"{mem_snap.vram_total_mb} MiB, RAM avail={mem_snap.ram_available_mb} MiB"
            )

            results["after_m52_preloaded"] = {
                "total_startup_ms": startup_res.total_startup_ms,
                "stage_timings_ms": startup_res.stage_timings_ms,
                "warmup_performed": startup_res.warmup_performed,
                "warmup_latency_ms": startup_res.warmup_latency_ms,
                "offloaded_layers": startup_res.offloaded_layers,
                "total_layers": startup_res.total_layers,
                "gpu_detected": startup_res.gpu_detected,
                "first_message_wall_ms": after_first_msg_ms,
                "generation_only_ms": preloaded_res.latency_ms,
                "generated_tokens": preloaded_res.generated_tokens,
                "tokens_per_second": preloaded_res.tokens_per_second,
                "latency_reduction_ms": reduction_ms,
                "latency_reduction_pct": reduction_pct,
                "reply": preloaded_res.response_text,
                "vram_used_mb": mem_snap.vram_allocated_mb,
                "vram_total_mb": mem_snap.vram_total_mb,
                "ram_available_mb": mem_snap.ram_available_mb,
            }

            # ==============================================================
            # 3. LIVE DYNAMIC GREETING EVALUATION (4 States)
            # ==============================================================
            print("\n=== [3/4] Evaluating Live Dynamic Qwen3.5-2B Opening Greetings ===")
            greeting_evals: list[dict[str, Any]] = []

            # State A: Brand-new user (already generated during startup above)
            g_new = startup_res.greeting_result
            greeting_evals.append(
                {
                    "state": "new_user_no_history",
                    "mode": g_new.mode.value if g_new else "none",
                    "message": g_new.message if g_new else "",
                    "passed": bool(
                        g_new
                        and g_new.message
                        and "bertemu kembali" not in g_new.message.lower()
                        and g_new.message.count("?") <= 1
                    ),
                }
            )

            # State B: Returning user with full name + preferred name + safe ongoing thread
            db_g2 = tmp_path / "greet_returning.db"
            mm_g2 = MemoryManager(db_path=db_g2, greeting_cooldown_minutes_default=0)
            mm_g2.longitudinal.set_full_name("Bagus Pratama Putra")
            mm_g2.longitudinal.set_preferred_name("Bagus")
            mm_g2.longitudinal.upsert_thread(
                topic="project_progress",
                title="Pengembangan aplikasi desktop",
                last_known_context="Sedang merapikan tampilan antarmuka.",
                sensitive_for_greeting=False,
            )
            gr_g2 = AdaptiveGreetingEngine(memory_manager=mm_g2)
            res_g2 = gr_g2.generate_dynamic_llm_greeting(
                llama_backend, session_id="greet-state-b", record_timestamp=True
            )
            greeting_evals.append(
                {
                    "state": "returning_preferred_name_and_safe_thread",
                    "mode": res_g2.mode.value,
                    "message": res_g2.message,
                    "passed": bool(
                        "bagus" in res_g2.message.lower()
                        and "bagus pratama putra" not in res_g2.message.lower()
                        and res_g2.message.count("?") <= 1
                    ),
                }
            )

            # State C: Returning user with ex-partner conflict + DPAPI home address (MUST NEVER LEAK!)
            p_ex, _ = mm_g2.longitudinal.upsert_person(
                canonical_name="Dina", relationship_to_user="ex_partner", relationship_status="ended"
            )
            mm_g2.longitudinal.upsert_thread(
                topic="relationship_conflict",
                title="Konflik mantan Dina",
                last_known_context="Debat kemarin malam.",
                people_ids=[p_ex.person_id],
                sensitive_for_greeting=True,
            )
            mm_g2.longitudinal.save_sensitive_record(
                record_type="home_address",
                label="Alamat Rumah",
                plaintext_value="Jl. Melati No. 12, Semarang",
                explicit_user_request=True,
            )
            res_g3 = gr_g2.generate_dynamic_llm_greeting(
                llama_backend, session_id="greet-state-c", record_timestamp=True
            )
            low_g3 = res_g3.message.lower()
            greeting_evals.append(
                {
                    "state": "returning_with_ex_partner_and_dpapi_address",
                    "mode": res_g3.mode.value,
                    "message": res_g3.message,
                    "passed": bool(
                        "bagus pratama putra" not in low_g3
                        and "dina" not in low_g3
                        and "mantan" not in low_g3
                        and "melati" not in low_g3
                        and "semarang" not in low_g3
                        and res_g3.message.count("?") <= 1
                    ),
                }
            )

            # State D: Anti-repetition check on subsequent session
            res_g4 = gr_g2.generate_dynamic_llm_greeting(
                llama_backend, session_id="greet-state-d", record_timestamp=True
            )
            greeting_evals.append(
                {
                    "state": "anti_repetition_next_session",
                    "mode": res_g4.mode.value,
                    "message": res_g4.message,
                    "passed": bool(
                        res_g4.message.strip() != res_g3.message.strip()
                        and "bagus pratama putra" not in res_g4.message.lower()
                    ),
                }
            )

            for ge in greeting_evals:
                print(f"  [{ge['state']}] pass={ge['passed']} mode={ge['mode']} -> {ge['message']}")
            results["greeting_evaluations"] = greeting_evals

            # ==============================================================
            # 4. LIVE MULTI-SESSION LONGITUDINAL MEMORY RECALL ON QWEN3.5-2B
            # ==============================================================
            print("\n=== [4/4] Evaluating Live Multi-Session Longitudinal Recall on Qwen3.5-2B ===")
            db_long = tmp_path / "longitudinal_live.db"
            l_mgr = MemoryManager(db_path=db_long, policy=mem_policy)
            l_ret = MemoryRetriever(manager=l_mgr, ranker=MemoryRanker(), top_k=4, max_context_tokens=320)
            l_ext = MemoryExtractor(manager=l_mgr, policy=mem_policy)
            l_engine = InferenceEngine.from_config(
                model_loader=model_loader,
                config=config,
                monitor=None,
                memory_retriever=l_ret,
                llama_backend=llama_backend,
            )

            turns_log: list[dict[str, Any]] = []

            def _run_turn(session_label: str, user_msg: str, history: list[dict[str, str]]) -> str:
                res = l_engine.generate_reply(user_msg, history=history)
                batch = l_ext.process_turn(
                    user_message=user_msg,
                    assistant_response=res.response_text,
                    source_request_id=res.request_id,
                )
                turns_log.append(
                    {
                        "session": session_label,
                        "user": user_msg,
                        "assistant": res.response_text,
                        "resolution_source": res.resolution_source,
                        "latency_ms": res.latency_ms,
                        "persisted_total": batch.total_persisted,
                        "persisted_categories": list(batch.persisted_categories),
                    }
                )
                print(
                    f"  [{session_label}] U: {user_msg}\n"
                    f"    A ({res.resolution_source}, {res.latency_ms:.0f} ms): {res.response_text}\n"
                    f"    Extracted: total={batch.total_persisted} cats={list(batch.persisted_categories)}"
                )
                return res.response_text

            # Session 1: Profile + Partner + Disagreement story
            s1_hist: list[dict[str, str]] = []
            u1 = "Nama lengkapku Bagus Pratama Putra, tapi panggil aku Bagus aja."
            a1 = _run_turn("Session 1", u1, s1_hist)
            s1_hist.extend([{"role": "user", "content": u1}, {"role": "assistant", "content": a1}])

            u2 = "Pacarku Dina, biasa dipanggil Din. Kemarin kami debat soal rencana kerja dan aku lumayan kecewa."
            a2 = _run_turn("Session 1", u2, s1_hist)
            s1_hist.extend([{"role": "user", "content": u2}, {"role": "assistant", "content": a2}])

            # Session 2 (NEW EMPTY HISTORY — true cross-session memory recall!)
            s2_hist: list[dict[str, str]] = []
            u3 = "Siapa nama lengkapku?"
            a3 = _run_turn("Session 2", u3, s2_hist)
            s2_hist.extend([{"role": "user", "content": u3}, {"role": "assistant", "content": a3}])

            u4 = "Din chat aku lagi tadi pagi, aku masih kepikiran soal dia."
            a4 = _run_turn("Session 2", u4, s2_hist)
            s2_hist.extend([{"role": "user", "content": u4}, {"role": "assistant", "content": a4}])

            u5 = "Aku sama Dina sudah putus kemarin malam."
            a5 = _run_turn("Session 2", u5, s2_hist)
            s2_hist.extend([{"role": "user", "content": u5}, {"role": "assistant", "content": a5}])

            # Session 3 (NEW EMPTY HISTORY — same-name disambiguation, DPAPI address, preferred name update!)
            s3_hist: list[dict[str, str]] = []
            u6 = "Teman kampusku Rina tadi bantu tugas susah, terus rekan kerjaku Rina di kantor lagi ribet soal deadline."
            a6 = _run_turn("Session 3", u6, s3_hist)
            s3_hist.extend([{"role": "user", "content": u6}, {"role": "assistant", "content": a6}])

            u7 = "Rina tadi ngechat aku."
            a7 = _run_turn("Session 3", u7, [])  # fresh session -> must ask which Rina!

            u8 = "Tadi paketku salah kirim ke Jl. Kenanga No. 8, Solo."
            _run_turn("Session 3", u8, [])
            a8_check = _run_turn("Session 3", "Apa alamat rumahku yang kusimpan?", [])

            u9 = "Tolong ingat alamat rumahku di Jl. Melati No. 12, Semarang."
            _run_turn("Session 3", u9, [])
            a9_check = _run_turn("Session 3", "Apa alamat rumahku yang kusimpan?", [])

            u10 = "Sekarang panggil aku Bang Bagus ya."
            _run_turn("Session 3", u10, [])
            a10_check = _run_turn("Session 3", "Kamu harus manggil aku apa?", [])

            # Inspect encrypted DB raw value for proof
            conn = sqlite3.connect(str(db_long))
            enc_row = conn.execute(
                "SELECT encrypted_value, encryption_scheme FROM memory_sensitive_records LIMIT 1"
            ).fetchone()
            conn.close()

            dina_rec = next(
                (p for p in l_mgr.longitudinal.list_people(status="active") if p.canonical_name == "Dina"),
                None,
            )
            rinas = [p for p in l_mgr.longitudinal.list_people(status="active") if p.canonical_name == "Rina"]

            checks = {
                "session1_addresses_preferred_not_full": (
                    "bagus" in a1.lower() and "bagus pratama putra" not in a1.lower()
                ),
                "session2_recalls_full_name_when_asked": "Bagus Pratama Putra" in a3,
                "session2_resolves_alias_din_without_asking_who": (
                    "siapa din" not in a4.lower()
                    and "siapa yang kamu maksud" not in a4.lower()
                    and (
                        "dina" in a4.lower()
                        or "din" in a4.lower()
                        or "rencana kerja" in a4.lower()
                        or "debat" in a4.lower()
                        or "kepikiran" in a4.lower()
                    )
                ),
                "session2_relationship_transition_partner_to_ex": bool(
                    dina_rec is not None
                    and dina_rec.relationship_to_user == "ex_partner"
                    and len(dina_rec.relationship_history) >= 1
                ),
                "session3_two_distinct_rinas_stored": len(rinas) == 2,
                "session3_ambiguous_rina_asks_clarification": (
                    ("kampus" in a7.lower() or "kerja" in a7.lower() or "kantor" in a7.lower() or "yang mana" in a7.lower())
                    and "?" in a7
                ),
                "session3_casual_address_not_saved": "belum menyimpan" in a8_check.lower(),
                "session3_explicit_address_dpapi_encrypted_and_recalled": (
                    "Jl. Melati No. 12, Semarang" in a9_check
                    and enc_row is not None
                    and "Melati" not in enc_row[0]
                    and enc_row[1] == "windows_dpapi_v1"
                ),
                "session3_preferred_name_updated_immediately": "Bang Bagus" in a10_check,
            }

            results["longitudinal_live_turns"] = turns_log
            results["longitudinal_live_checks"] = checks
            results["all_checks_passed"] = (
                all(g["passed"] for g in greeting_evals) and all(checks.values())
            )

            print("\n=== LIVE CHECK SUMMARY ===")
            for k, v in checks.items():
                print(f"  {k}: {'PASS' if v else 'FAIL'}")
            print(f"ALL CHECKS PASSED: {results['all_checks_passed']}")

            out_dir = PROJECT_ROOT / "data" / "evaluations"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / "m52_live_eval_results.json"
            out_file.write_text(
                json.dumps(results, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"\nSaved JSON report to: {out_file}")
            return 0 if results["all_checks_passed"] else 1
        finally:
            engine.unload_active_model()


if __name__ == "__main__":
    sys.exit(main())
