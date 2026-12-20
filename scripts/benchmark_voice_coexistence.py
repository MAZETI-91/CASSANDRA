"""Full-Stack Coexistence & Resource Benchmark for CASSANDRA Voice V0.1 (Sections 9 & 10).

Runs live local Wake Word (real Windows microphone capture + explicit resampling + openWakeWord
ONNX CPUExecutionProvider) SIMULTANEOUSLY alongside:
- CassandraCoreRuntime (Tauri Local API Server)
- Gemma 4 E4B Q4_K_M Full-VRAM D3 (real llama-server.exe CUDA inference)
- EmbeddingGemma-300M CPU runtime (real local knowledge ingestion & hybrid vector search)
- Existing personal memory & RAG pipeline (on an isolated temporary SQLite DB; production
  data/cassandra.db strictly untouched and verified via SHA-256 + PRAGMA integrity_check).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.backends.llama_cpp_backend import measure_llama_memory_snapshot
from core.local_api_server import CassandraCoreRuntime, create_api_server
from rag.multimodal_ingestor import MultimodalKnowledgeIngestor

PROD_DB = PROJECT_ROOT / "data" / "cassandra.db"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _integrity_check(p: Path) -> str:
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        row = con.execute("PRAGMA integrity_check;").fetchone()
        return str(row[0]) if row else "unknown"
    finally:
        con.close()


def _count_llama_procs() -> int:
    res = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Measure-Object).Count",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int((res.stdout or "0").strip())
    except ValueError:
        return 0


def _http_json(base_url: str, token: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _chat_sse(base_url: str, token: str, message: str) -> tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/stream",
        data=json.dumps({"message": message, "use_single_session": True}).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        raw = resp.read().decode("utf-8")
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    done_payload: dict = {}
    for frame in raw.split("\n\n"):
        if not frame.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines and ev_name == "done":
            done_payload = json.loads("\n".join(data_lines))
    return done_payload, wall_ms


def _measure_process_cpu(proc: psutil.Process, duration_s: float = 4.0) -> float:
    """Measure normalized process CPU % (0-100% of total logical cores) over ``duration_s``."""
    ncpu = max(1, psutil.cpu_count(logical=True) or 1)
    proc.cpu_percent(interval=None)
    time.sleep(duration_s)
    raw = proc.cpu_percent(interval=None)
    return round(raw / float(ncpu), 2)


def main() -> int:
    out_json = Path(
        r"C:\Users\muham\.gemini\antigravity\brain\10d430ab-5337-4bb2-8861-c8cc6c7dbd45\scratch\voice_v0_1_coexistence_benchmark.json"
    )
    sha_before = _sha256(PROD_DB)
    proc = psutil.Process()

    report: dict[str, Any] = {
        "prod_db_sha256_before": sha_before,
        "logical_cpu_count": psutil.cpu_count(logical=True),
    }

    with tempfile.TemporaryDirectory(prefix="cassandra_voice_coexist_") as td:
        tmp = Path(td)
        knowledge_dir = tmp / "knowledge"
        knowledge_dir.mkdir(parents=True, exist_ok=True)
        doc_path = knowledge_dir / "voice_architecture_note.md"
        doc_path.write_text(
            "# CASSANDRA Voice V0.1 Note\n"
            "CASSANDRA uses openWakeWord on ONNX Runtime CPUExecutionProvider with zero VRAM allocation.\n"
            "The primary LLM remains Gemma 4 E4B Q4_K_M Full-VRAM D3.\n",
            encoding="utf-8",
        )

        runtime = CassandraCoreRuntime(
            db_path=tmp / "cassandra_eval.db",
            rag_db_path=tmp / "rag_eval.db",
            conv_db_path=tmp / "conv_eval.db",
            pid_registry_path=tmp / "pids_eval.json",
            skip_preload=True,
        )
        runtime.knowledge_dir = knowledge_dir
        runtime.ingestor = MultimodalKnowledgeIngestor(
            runtime.rag_store,
            embedding_backend=runtime.embedding_client,
            vision_service=runtime.vision_service,
            knowledge_root=knowledge_dir,
            assets_cache_root=tmp / "rag_assets",
        )
        token = "voice-coexist-eval"
        srv = create_api_server(runtime, host="127.0.0.1", port=0, token=token)
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        try:
            # Seed owner fact in isolated DB
            with runtime.memory_manager.profile_context.bound(
                runtime.owner_profile.profile_id, runtime.speaker_service.speaker
            ):
                runtime.memory_extractor.process_turn(
                    user_message="Nama lengkapku Muhamad Aris Setiawan. Aku kuliah di UDINUS Semarang jurusan Teknik Informatika.",
                    source_request_id="seed-coexist",
                )

            # 1. Load Gemma 4 E4B Full-VRAM D3 primary profile (Wake Word still OFF)
            primary_prof = runtime.profile_catalog.primary_profile
            runtime.llama_backend.apply_profile(primary_prof)
            t_boot = time.perf_counter()
            runtime.llama_backend.load()
            gemma_boot_s = round(time.perf_counter() - t_boot, 2)

            # Baseline measurements (Wake Word OFF)
            snap_baseline = measure_llama_memory_snapshot()
            rss_baseline_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
            cpu_idle_pct = _measure_process_cpu(proc, duration_s=3.5)

            done_base, gemma_base_ms = _chat_sse(
                base_url,
                token,
                "Siapa nama lengkapku dan di mana aku kuliah?",
            )
            base_meta = (done_base.get("message") or {}).get("meta") or {}
            base_reply = str((done_base.get("message") or {}).get("content") or "")

            report["baseline_wake_off"] = {
                "gemma_boot_s": gemma_boot_s,
                "python_rss_mb": rss_baseline_mb,
                "process_cpu_idle_pct": cpu_idle_pct,
                "vram_allocated_mb": snap_baseline.vram_allocated_mb,
                "ram_available_mb": snap_baseline.ram_available_mb,
                "gemma_wall_ms": gemma_base_ms,
                "gemma_tps": base_meta.get("tokens_per_second"),
                "gemma_reply_ok": ("muhamad aris setiawan" in base_reply.lower() and "udinus" in base_reply.lower()),
                "gemma_reply": base_reply,
            }
            print("BASELINE_DONE:", json.dumps(report["baseline_wake_off"], ensure_ascii=False), flush=True)

            # 2. Enable LIVE Wake Word (real Windows mic + openWakeWord ONNX CPU)
            snap_pre_ww = measure_llama_memory_snapshot()
            rss_pre_ww = proc.memory_info().rss / (1024.0 * 1024.0)
            code_en, res_en = _http_json(base_url, token, "POST", "/v1/voice/wake-word/enable", {})
            assert code_en == 200 and res_en["ok"] is True

            # Continuous live listening window (10 seconds) to measure steady-state CPU/RAM/VRAM/capture
            cpu_active_pct = _measure_process_cpu(proc, duration_s=10.0)
            _, ww_status_mid = _http_json(base_url, token, "GET", "/v1/voice/wake-word/status")
            snap_ww_active = measure_llama_memory_snapshot()
            rss_ww_active = proc.memory_info().rss / (1024.0 * 1024.0)
            vram_delta_ww = (
                round((snap_ww_active.vram_allocated_mb or 0.0) - (snap_pre_ww.vram_allocated_mb or 0.0), 2)
                if snap_ww_active.vram_allocated_mb is not None and snap_pre_ww.vram_allocated_mb is not None
                else 0.0
            )

            report["wake_word_active_standby"] = {
                "state": ww_status_mid["state"],
                "microphone_active": ww_status_mid["microphone_active"],
                "device_name": ww_status_mid["device_name"],
                "native_samplerate": ww_status_mid["native_samplerate"],
                "target_samplerate": ww_status_mid["target_samplerate"],
                "execution_provider": ww_status_mid["metrics"]["execution_provider"],
                "vad_enabled": ww_status_mid["vad_enabled"],
                "vad_threshold": ww_status_mid["vad_threshold"],
                "vad_execution_provider": ww_status_mid["metrics"]["vad_execution_provider"],
                "avg_vad_infer_ms": ww_status_mid["metrics"]["avg_vad_infer_ms"],
                "init_time_ms": ww_status_mid["metrics"]["init_time_ms"],
                "onnx_delta_ram_mb": ww_status_mid["metrics"]["onnx_delta_ram_mb"],
                "python_rss_before_mb": round(rss_pre_ww, 2),
                "python_rss_active_mb": round(rss_ww_active, 2),
                "python_rss_delta_mb": round(rss_ww_active - rss_pre_ww, 2),
                "process_cpu_active_pct": cpu_active_pct,
                "frames_processed_10s": ww_status_mid["metrics"]["frames_processed"],
                "dropped_frames": ww_status_mid["metrics"]["dropped_frames"],
                "overflow_count": ww_status_mid["metrics"]["overflow_count"],
                "avg_frame_infer_ms": ww_status_mid["metrics"]["avg_frame_infer_ms"],
                "avg_capture_latency_ms": ww_status_mid["metrics"]["avg_capture_latency_ms"],
                "pre_roll_buffer_bytes": ww_status_mid["metrics"]["pre_roll_buffer_bytes"],
                "vram_before_mb": snap_pre_ww.vram_allocated_mb,
                "vram_active_mb": snap_ww_active.vram_allocated_mb,
                "dedicated_vram_delta_mb": vram_delta_ww,
                "ram_available_mb": snap_ww_active.ram_available_mb,
            }
            print("WAKE_ACTIVE_DONE:", json.dumps(report["wake_word_active_standby"], ensure_ascii=False), flush=True)

            # 3. Run EmbeddingGemma-300M CPU RAG ingest + search + Gemma D3 inference WHILE Wake Word listens!
            t_ing = time.perf_counter()
            code_ing, res_ing = _http_json(
                base_url, token, "POST", "/v1/knowledge/ingest", {"file_path": str(doc_path)}
            )
            ingest_ms = round((time.perf_counter() - t_ing) * 1000.0, 2)

            code_srch, res_srch = _http_json(
                base_url, token, "POST", "/v1/knowledge/search", {"query": "openWakeWord CPUExecutionProvider", "top_k": 3}
            )

            runtime.reset_companion_session()
            done_co, gemma_co_ms = _chat_sse(
                base_url,
                token,
                "Siapa nama lengkapku dan di mana aku kuliah?",
            )
            co_meta = (done_co.get("message") or {}).get("meta") or {}
            co_reply = str((done_co.get("message") or {}).get("content") or "")
            _, ww_status_after_co = _http_json(base_url, token, "GET", "/v1/voice/wake-word/status")
            snap_after_co = measure_llama_memory_snapshot()

            report["concurrent_full_stack"] = {
                "embedding_ingest_ok": bool(code_ing == 200 and res_ing.get("ok")),
                "embedding_ingest_status": res_ing.get("status"),
                "embedding_ingest_chunks": res_ing.get("chunks"),
                "embedding_ingest_message": res_ing.get("message"),
                "embedding_ingest_ms": ingest_ms,
                "embedding_search_hits": len(res_srch.get("hits") or []) if code_srch == 200 else 0,
                "embedding_vector_used": bool(
                    any((h.get("vector_score") or 0) > 0 for h in (res_srch.get("hits") or []))
                )
                if code_srch == 200
                else False,
                "embedding_server_active": bool(
                    runtime.embedding_client.is_running()
                    if hasattr(runtime.embedding_client, "is_running")
                    else False
                ),
                "gemma_wall_ms": gemma_co_ms,
                "gemma_tps": co_meta.get("tokens_per_second"),
                "gemma_reply_ok": ("muhamad aris setiawan" in co_reply.lower() and "udinus" in co_reply.lower()),
                "gemma_reply": co_reply,
                "wake_word_still_standby": ww_status_after_co["state"] == "STANDBY",
                "wake_word_frames_total": ww_status_after_co["metrics"]["frames_processed"],
                "wake_word_dropped_frames": ww_status_after_co["metrics"]["dropped_frames"],
                "vram_allocated_mb": snap_after_co.vram_allocated_mb,
                "ram_available_mb": snap_after_co.ram_available_mb,
            }
            print("CONCURRENT_DONE:", json.dumps(report["concurrent_full_stack"], ensure_ascii=False), flush=True)

            # 4. Disable Wake Word cleanly & verify mic released
            code_dis, res_dis = _http_json(base_url, token, "POST", "/v1/voice/wake-word/disable", {})
            assert code_dis == 200
            report["after_disable"] = {
                "state": res_dis["wake_word"]["state"],
                "microphone_active": res_dis["wake_word"]["microphone_active"],
            }
        finally:
            srv.shutdown()
            runtime.shutdown()
            time.sleep(1.5)

    sha_after = _sha256(PROD_DB)
    report["after_shutdown"] = {
        "orphan_llama_procs": _count_llama_procs(),
        "prod_db_sha256_after": sha_after,
        "prod_db_untouched": sha_before == sha_after,
        "prod_db_integrity_check": _integrity_check(PROD_DB),
        "wake_word_final_state": runtime.wake_word_service.get_state().value,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("COEXISTENCE_COMPLETE:", json.dumps(report["after_shutdown"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
