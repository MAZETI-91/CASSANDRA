"""Live Acceptance Benchmark for CASSANDRA P0 — Group F (Actual Gemma 4 E4B Q4_K_M Full-VRAM D3).

Runs against an ISOLATED temporary SQLite database (NEVER modifies production data/cassandra.db)
through the REAL authenticated loopback HTTP/SSE server (`core/local_api_server.py`) and the
REAL signed `llama-server.exe` running `gemma4-e4b-q4-k-m-text-fullvram`.

Outputs structured JSON metrics (with privacy-safe traces) to a scratch path for inclusion in
`docs/benchmarks/P0_PERSONAL_MEMORY_LIVE_GEMMA_ACCEPTANCE.md`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.local_api_server import CassandraCoreRuntime, create_api_server


def _http_json(base_url: str, token: str, method: str, path: str, body: Optional[dict] = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _chat_sse(base_url: str, token: str, message: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/stream",
        data=json.dumps({"message": message, "use_single_session": True}).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    events: list[tuple[str, dict]] = []
    done_payload: dict[str, Any] = {}
    err_payload: Optional[dict[str, Any]] = None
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
        if data_lines:
            parsed = json.loads("\n".join(data_lines))
            events.append((ev_name, parsed))
            if ev_name == "done":
                done_payload = parsed
            elif ev_name == "error":
                err_payload = parsed
    return {
        "wall_ms": elapsed_ms,
        "done": done_payload,
        "error": err_payload,
        "event_names": [e for e, _ in events],
    }


def _wait_ready(runtime: CassandraCoreRuntime, timeout_s: float = 120.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = runtime.runtime_status()
        status = st["startup"]["status"]
        if status in ("ready", "error"):
            return st
        time.sleep(0.5)
    return runtime.runtime_status()


def _count_llama_procs() -> int:
    n = 0
    for p in psutil.process_iter(["name"]):
        try:
            if (p.info.get("name") or "").lower() == "llama-server.exe":
                n += 1
        except Exception:
            pass
    return n


def _boot_live(tmp_dir: Path, label: str) -> tuple[CassandraCoreRuntime, Any, str, str, dict[str, Any]]:
    t0 = time.perf_counter()
    runtime = CassandraCoreRuntime(
        db_path=tmp_dir / "cassandra_live_f.db",
        rag_db_path=tmp_dir / "rag_live_f.db",
        conv_db_path=tmp_dir / "conv_live_f.db",
        pid_registry_path=tmp_dir / "runtime_pids_live_f.json",
        skip_preload=True,
    )
    sw = runtime.switch_profile("gemma4-e4b-q4-k-m-text-fullvram", remember=False)
    boot_s = round(time.perf_counter() - t0, 2)
    st = runtime.runtime_status()
    if not sw.get("success") or not st.get("is_loaded"):
        runtime.shutdown()
        raise RuntimeError(f"[{label}] Gemma Full-VRAM startup failed: {sw}")

    token = f"live-f-token-{label}"
    srv = create_api_server(runtime, token=token, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    st["boot_seconds"] = boot_s
    return runtime, srv, f"http://127.0.0.1:{port}", token, st


def run_group_f(out_json_path: Path) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="cassandra_p0_live_f_"))
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "llama_procs_before": _count_llama_procs(),
        "session1_startup": None,
        "session2_startup": None,
        "turns": [],
        "checks": {},
        "all_passed": False,
    }
    try:
        # ---- SESSION 1: Fresh isolated DB -> Store owner & Cici facts -> Immediate live retrieval & Q&A ----
        rt1, srv1, url1, tok1, st1 = _boot_live(tmp_dir, "s1")
        report["session1_startup"] = {
            "active_model_id": st1["active_model_id"],
            "display_name": st1["display_name"],
            "residency_mode": st1["residency_mode"],
            "full_vram_resident": st1["full_vram_resident"],
            "cuda_model_buffer_mb": st1["cuda_model_buffer_mb"],
            "cpu_mapped_buffer_mb": st1["cpu_mapped_buffer_mb"],
            "cuda_host_model_buffer_mb": st1["cuda_host_model_buffer_mb"],
            "graph_splits": st1["graph_splits"],
            "offloaded_layers": st1["offloaded_layers"],
            "total_layers": st1["total_layers"],
            "boot_seconds": st1["boot_seconds"],
            "memory": st1["memory"],
        }
        print(f"[S1 READY] {st1['active_model_id']} | residency={st1['residency_mode']} | CUDA0={st1['cuda_model_buffer_mb']} MiB | CPU_Mapped={st1['cpu_mapped_buffer_mb']} MiB | boot={st1['boot_seconds']}s")

        def _run_turn(session_tag: str, step_id: str, url: str, tok: str, prompt: str) -> dict[str, Any]:
            res = _chat_sse(url, tok, prompt)
            done = res["done"]
            msg = done.get("message") or {}
            meta = msg.get("meta") or {}
            rec = {
                "session": session_tag,
                "step_id": step_id,
                "prompt": prompt,
                "reply": msg.get("content", ""),
                "error": res["error"],
                "wall_ms": res["wall_ms"],
                "latency_ms": meta.get("latency_ms"),
                "tokens_per_second": meta.get("tokens_per_second"),
                "prompt_tokens": meta.get("prompt_tokens"),
                "generated_tokens": meta.get("generated_tokens"),
                "memory_operation_status": done.get("memory_operation_status"),
                "memory_saved_count": meta.get("memory_saved_count"),
                "memory_verified_in_db": meta.get("memory_verified_in_db"),
                "retrieval_trace": done.get("memory_retrieval_trace"),
                "write_trace": done.get("memory_write_trace"),
            }
            report["turns"].append(rec)
            print(
                f"  [{session_tag}:{step_id}] op={rec['memory_operation_status']} saved={rec['memory_saved_count']} "
                f"verif={rec['memory_verified_in_db']} tps={rec['tokens_per_second']} lat={rec['latency_ms']}ms\n"
                f"    USER: {prompt}\n"
                f"    AI  : {rec['reply']}"
            )
            return rec

        try:
            # F1: Explicit Owner Fact Storage
            t1 = _run_turn("S1", "F1a_store_owner_name", url1, tok1, "Nama lengkapku Muhamad Aris Setiawan. Panggil aku Aris.")
            t2 = _run_turn("S1", "F1b_store_owner_edu_hobby", url1, tok1, "Aku kuliah di UDINUS jurusan Teknik Informatika. Hobiku main gitar akustik.")

            # F2: Explicit Cici Person-Fact Storage
            t3 = _run_turn("S1", "F2a_store_cici_identity", url1, tok1, "Pacarku namanya Cinta Dina Puspita, aku biasa manggil dia Cici.")
            t4 = _run_turn("S1", "F2b_store_cici_edu", url1, tok1, "Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat.")

            # Check Memory & People APIs right after writes
            _, mem_api = _http_json(url1, tok1, "GET", "/v1/memory/items")
            _, people_api = _http_json(url1, tok1, "GET", "/v1/people")
            mem_map = {i["memory_key"]: i["memory_value"] for i in mem_api.get("items", [])}
            cici_list = [p for p in people_api.get("people", []) if not p.get("is_owner")]
            cici_facts = {f["fact_key"]: f["fact_value"] for f in (cici_list[0].get("facts", []) if cici_list else [])}

            # F3: Immediate Owner Retrieval (Direct + Live Gemma LLM Path)
            t5a = _run_turn("S1", "F3a_owner_fullname_direct", url1, tok1, "Siapa nama lengkapku?")
            t5b = _run_turn("S1", "F3b_owner_fullname_gemma_llm", url1, tok1, "Tolong jelaskan nama lengkapku, kampusku, dan jurusanku secara singkat ya.")

            # F4: Immediate Live Gemma Cici Retrieval (Full name, university, major, zero cross-subject leakage)
            t6a = _run_turn("S1", "F4a_cici_fullname_gemma", url1, tok1, "Siapa nama lengkap Cici?")
            t6b = _run_turn("S1", "F4b_cici_university_gemma", url1, tok1, "Cici kuliah di mana?")
            t6c = _run_turn("S1", "F4c_cici_major_gemma", url1, tok1, "Apa jurusan Cici?")

            # F5: Q&A Follow-Up Automatic Persistence (Live P0-B Scenario)
            t7a = _run_turn("S1", "F5a_ask_missing_location", url1, tok1, "Aku tinggal di mana?")
            t7b = _run_turn("S1", "F5b_answer_missing_location", url1, tok1, "Semarang")
            t7c = _run_turn("S1", "F5c_recall_new_location", url1, tok1, "Aku tinggal di mana?")

            _, mem_api_after_qa = _http_json(url1, tok1, "GET", "/v1/memory/items")
            mem_map_qa = {i["memory_key"]: i["memory_value"] for i in mem_api_after_qa.get("items", [])}
            _, traces_api = _http_json(url1, tok1, "GET", "/v1/diagnostics/memory_traces?limit=20")
            traces_blob = json.dumps(traces_api.get("traces", []), ensure_ascii=False)
            report["session1_memory_keys"] = sorted(mem_map_qa.keys())
            report["session1_cici_fact_keys"] = sorted(cici_facts.keys())
            report["session1_trace_privacy_ok"] = (
                "Muhamad Aris Setiawan" not in traces_blob
                and "Cinta Dina Puspita" not in traces_blob
                and "main gitar akustik" not in traces_blob
            )
        finally:
            srv1.shutdown()
            rt1.shutdown()
            time.sleep(1.5)

        report["llama_procs_between_sessions"] = _count_llama_procs()

        # ---- SESSION 2: Cold Restart against SAME temp SQLite DB -> Verify Full Persistence + Live Gemma Recall ----
        rt2, srv2, url2, tok2, st2 = _boot_live(tmp_dir, "s2")
        report["session2_startup"] = {
            "active_model_id": st2["active_model_id"],
            "residency_mode": st2["residency_mode"],
            "full_vram_resident": st2["full_vram_resident"],
            "cuda_model_buffer_mb": st2["cuda_model_buffer_mb"],
            "cpu_mapped_buffer_mb": st2["cpu_mapped_buffer_mb"],
            "boot_seconds": st2["boot_seconds"],
            "memory": st2["memory"],
        }
        print(f"[S2 READY AFTER COLD RESTART] {st2['active_model_id']} | boot={st2['boot_seconds']}s")
        try:
            t8a = _run_turn("S2", "F6a_restart_owner_fullname", url2, tok2, "Siapa nama lengkapku?")
            t8b = _run_turn("S2", "F6b_restart_cici_fullname", url2, tok2, "Siapa nama lengkap Cici?")
            t8c = _run_turn("S2", "F6c_restart_cici_uni_major", url2, tok2, "Cici kuliah di mana dan jurusannya apa?")
            t8d = _run_turn("S2", "F6d_restart_owner_hobby", url2, tok2, "Apa hobiku?")
        finally:
            srv2.shutdown()
            rt2.shutdown()
            time.sleep(1.5)

        report["llama_procs_after"] = _count_llama_procs()

        # Evaluate strict acceptance checks
        checks = {
            "F0_gemma_full_vram_active": bool(
                st1["active_model_id"] == "gemma4-e4b-q4-k-m-text-fullvram"
                and st1["full_vram_resident"] is True
                and st1["cpu_mapped_buffer_mb"] == 0.0
            ),
            "F1_explicit_owner_facts_stored": bool(
                t1["memory_operation_status"] in ("PERSISTED", "UPDATED")
                and t2["memory_operation_status"] in ("PERSISTED", "UPDATED")
                and mem_map.get("profile.full_name") == "Muhamad Aris Setiawan"
                and mem_map.get("education.institution") == "UDINUS"
                and mem_map.get("education.major") == "Teknik Informatika"
                and mem_map.get("profile.hobbies") == "main gitar akustik"
            ),
            "F2_explicit_cici_facts_stored": bool(
                t3["memory_operation_status"] in ("PERSISTED", "UPDATED")
                and t4["memory_operation_status"] in ("PERSISTED", "UPDATED")
                and len(cici_list) == 1
                and cici_list[0]["canonical_name"] == "Cinta Dina Puspita"
                and cici_facts.get("education.institution") == "UNNES"
                and cici_facts.get("education.major") == "Kesehatan Masyarakat"
            ),
            "F3_owner_fullname_direct_and_gemma_llm": bool(
                "muhamad aris setiawan" in t5a["reply"].lower()
                and "muhamad aris setiawan" in t5b["reply"].lower()
                and "udinus" in t5b["reply"].lower()
                and "teknik informatika" in t5b["reply"].lower()
                and t5b["memory_operation_status"] == "NO_CANDIDATE"
                and mem_map_qa.get("education.major") == "Teknik Informatika"
            ),
            "F4_cici_fullname_uni_major_zero_leakage": bool(
                "cinta dina puspita" in t6a["reply"].lower()
                and "unnes" in t6b["reply"].lower()
                and "udinus" not in t6b["reply"].lower()
                and "kesehatan masyarakat" in t6c["reply"].lower()
                and "teknik informatika" not in t6c["reply"].lower()
            ),
            "F5_qa_followup_persisted_and_recalled": bool(
                mem_map_qa.get("profile.location") == "Semarang"
                and "semarang" in t7c["reply"].lower()
            ),
            "F6_cold_restart_persistence_and_live_recall": bool(
                "muhamad aris setiawan" in t8a["reply"].lower()
                and "cinta dina puspita" in t8b["reply"].lower()
                and "unnes" in t8c["reply"].lower()
                and "kesehatan masyarakat" in t8c["reply"].lower()
                and "gitar" in t8d["reply"].lower()
            ),
            "F7_privacy_safe_diagnostics_and_clean_shutdown": bool(
                report["session1_trace_privacy_ok"]
                and report["llama_procs_between_sessions"] == 0
                and report["llama_procs_after"] == 0
            ),
        }
        report["checks"] = checks
        report["all_passed"] = all(checks.values())
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== GROUP F SUMMARY ===")
        for k, v in checks.items():
            print(f"  {'PASS' if v else 'FAIL'} | {k}")
        print(f"ALL PASSED: {report['all_passed']}")
        return report
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    out_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "p0_group_f_result.json"
    res = run_group_f(out_file)
    sys.exit(0 if res.get("all_passed") else 1)
