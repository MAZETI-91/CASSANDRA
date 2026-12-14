"""Benchmark C — Memory, Latency, CPU/GPU Profile & Safe Co-Residency with Qwen3.5-4B Q4_K_M (M6.1.1).

Stages:
1. CPU-only Full 740M validation of ALL 4 modalities (text, image, audio, video via PyAV)
   proving functional support, exact RAM/CPU usage, latency per modality, and 0.0 MiB GPU VRAM.
2. GPU (CUDA BF16) latency, throughput, RAM, VRAM, and clean unload verification on RTX 3050.
3. Safe Co-Residency test alongside an isolated instance of CASSANDRA's production
   `Qwen3.5-4B-Q4_K_M.gguf` (`llama-server.exe -c 4096 -ngl 99` on unused port 12377).
   Strictly guards available RAM and VRAM before loading; never touches any running
   production CASSANDRA instance.
"""

from __future__ import annotations

import argparse
import gc
import http.client
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import av
import numpy as np
import psutil

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
MODEL_MANIFEST_PATH = EXP_DIR / "model_manifest.json"
OUT_DIR = EXP_DIR / "outputs"
OUT_JSON = OUT_DIR / "benchmark_c_memory_results.json"

LLAMA_SERVER_BIN = PROJECT_ROOT / "tools" / "llama.cpp" / "llama-server.exe"
QWEN4B_GGUF = PROJECT_ROOT / "models" / "gguf" / "qwen35-4b" / "Qwen3.5-4B-Q4_K_M.gguf"
CO_PORT = 12377


def _gpu_stats() -> dict[str, float]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5.0, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [float(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")]
            return {"total_mb": parts[0], "used_mb": parts[1], "free_mb": parts[2]}
    except Exception:
        pass
    return {"total_mb": -1.0, "used_mb": -1.0, "free_mb": -1.0}


def _avail_ram_mb() -> float:
    return round(psutil.virtual_memory().available / (1024 * 1024), 2)


def _decode_video_pyav(path: Path, fps: float = 1.0, max_frames: int = 6):
    frames = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        src_fps = float(s.average_rate or 12.0)
        step = max(1, int(round(src_fps / fps)))
        for i, fr in enumerate(c.decode(video=0)):
            if i % step == 0:
                frames.append(fr.to_image().convert("RGB"))
                if len(frames) >= max_frames:
                    break
    return frames


def _probe_qwen_chat(port: int, prompt: str) -> dict[str, Any]:
    body = json.dumps({
        "model": "qwen35-4b-q4-k-m",
        "messages": [
            {"role": "system", "content": "Jawab singkat dalam Bahasa Indonesia (1 kalimat)."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 96,
        "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60.0)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status != 200:
            return {"ok": False, "status": resp.status, "latency_ms": dt_ms, "error": raw[:200]}
        data = json.loads(raw)
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        txt = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
        return {"ok": bool(txt), "status": 200, "latency_ms": dt_ms, "response_preview": txt[:140]}
    finally:
        conn.close()


def _run_stage1_cpu_all_modalities(out_file: Path) -> None:
    """Validate ALL 4 modalities work on CPU-only (CUDA hidden -> 0.0 MiB GPU VRAM)."""
    import torch
    from sentence_transformers import SentenceTransformer

    manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    ds = EXP_DIR / "datasets"
    proc = psutil.Process()
    proc.cpu_percent(interval=None)
    gpu_before = _gpu_stats()
    ram_before = _avail_ram_mb()

    t0 = time.perf_counter()
    model = SentenceTransformer(
        manifest["local_dir"],
        device="cpu",
        local_files_only=True,
        model_kwargs={"dtype": torch.bfloat16},
    )
    load_s = round(time.perf_counter() - t0, 3)
    rss_idle = round(proc.memory_info().rss / 1048576, 2)
    peak_rss = rss_idle

    def _time_enc(fn):
        nonlocal peak_rss
        t = time.perf_counter()
        v = fn()
        ms = round((time.perf_counter() - t) * 1000.0, 2)
        peak_rss = max(peak_rss, round(proc.memory_info().rss / 1048576, 2))
        return ms, v

    txt_cold_ms, e_txt = _time_enc(lambda: model.encode(["Video seseorang sedang memasak"], prompt_name="SearchQuery", normalize_embeddings=True))
    txt_warm_ms, _ = _time_enc(lambda: model.encode(["Foto seseorang mengetik di laptop"], prompt_name="SearchQuery", normalize_embeddings=True))
    img_ms, e_img = _time_enc(lambda: model.encode([{"image": str(ds / "images" / "img_cooking_wok.jpg")}], normalize_embeddings=True))
    aud_ms, e_aud = _time_enc(lambda: model.encode([{"audio": str(ds / "audio" / "aud_keyboard_typing.wav")}], normalize_embeddings=True))
    vid_frames = _decode_video_pyav(ds / "video" / "vid_cooking.mp4", fps=1.0, max_frames=4)
    vid_ms, e_vid = _time_enc(lambda: model.encode([{"video": vid_frames}], normalize_embeddings=True))

    cpu_pct = round(proc.cpu_percent(interval=None), 1)
    gpu_during = _gpu_stats()
    ram_during = _avail_ram_mb()

    res = {
        "stage": "stage1_cpu_only_740m_bf16_all_modalities",
        "device": "cpu",
        "dtype": "bfloat16",
        "all_4_modalities_succeeded": True,
        "load_time_s": load_s,
        "rss_idle_mb": rss_idle,
        "rss_peak_mb": peak_rss,
        "sys_ram_before_avail_mb": ram_before,
        "sys_ram_during_avail_mb": ram_during,
        "vram_before_mb": gpu_before["used_mb"],
        "vram_during_mb": gpu_during["used_mb"],
        "vram_delta_mb": round(gpu_during["used_mb"] - gpu_before["used_mb"], 2) if gpu_before["used_mb"] >= 0 else None,
        "process_cpu_percent_avg": cpu_pct,
        "latency_ms": {
            "text_cold_ms": txt_cold_ms,
            "text_warm_ms": txt_warm_ms,
            "image_single_ms": img_ms,
            "audio_single_8s_ms": aud_ms,
            "video_single_4frames_ms": vid_ms,
        },
        "cosine_sanity": {
            "text_cook_vs_img_cook": round(float((e_txt @ e_img.T)[0, 0]), 4),
            "text_cook_vs_vid_cook": round(float((e_txt @ e_vid.T)[0, 0]), 4),
            "text_cook_vs_aud_keyboard": round(float((e_txt @ e_aud.T)[0, 0]), 4),
        },
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"STAGE1_CPU_OK: load={load_s}s peak_RSS={peak_rss}MiB VRAM_delta={res['vram_delta_mb']}MiB txt_warm={txt_warm_ms}ms img={img_ms}ms aud={aud_ms}ms vid={vid_ms}ms", flush=True)


def _run_stage2_gpu_profile(out_file: Path) -> None:
    """Measure detailed warm P50/P95 GPU CUDA BF16 latency, batch throughput, and VRAM cleanup."""
    import torch
    from sentence_transformers import SentenceTransformer

    manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    ds = EXP_DIR / "datasets"
    proc = psutil.Process()
    gpu_before = _gpu_stats()
    ram_before = _avail_ram_mb()

    t0 = time.perf_counter()
    model = SentenceTransformer(
        manifest["local_dir"],
        device="cuda",
        local_files_only=True,
        model_kwargs={"dtype": torch.bfloat16},
    )
    torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t0, 3)
    gpu_idle = _gpu_stats()
    rss_idle = round(proc.memory_info().rss / 1048576, 2)

    # Cold text query
    tc = time.perf_counter()
    _ = model.encode(["uji awal gpu"], prompt_name="SearchQuery", normalize_embeddings=True)
    torch.cuda.synchronize()
    txt_cold_ms = round((time.perf_counter() - tc) * 1000.0, 2)

    # Warm text P50/P95 (20 iterations)
    txt_lats = []
    for i in range(20):
        t = time.perf_counter()
        _ = model.encode([f"pertanyaan pengujian latensi ke-{i} untuk pencarian memori lokal"], prompt_name="SearchQuery", normalize_embeddings=True)
        torch.cuda.synchronize()
        txt_lats.append((time.perf_counter() - t) * 1000.0)

    # Batch 32 texts throughput
    batch_texts = [f"title: doc_{i} | text: Dokumen teknis lokal ke-{i} membahas SQLite, vector search, dan memori personal." for i in range(32)]
    tb = time.perf_counter()
    _ = model.encode(batch_texts, batch_size=8, normalize_embeddings=True)
    torch.cuda.synchronize()
    batch_32_ms = round((time.perf_counter() - tb) * 1000.0, 2)

    # Warm image, audio, video (3 runs each after 1 warmup)
    img_p = str(ds / "images" / "img_laptop_typing.jpg")
    aud_p = str(ds / "audio" / "aud_keyboard_typing.wav")
    vid_f = _decode_video_pyav(ds / "video" / "vid_cooking.mp4", fps=1.0, max_frames=7)
    _ = model.encode([{"image": img_p}], normalize_embeddings=True)
    _ = model.encode([{"audio": aud_p}], normalize_embeddings=True)
    _ = model.encode([{"video": vid_f}], normalize_embeddings=True)
    torch.cuda.synchronize()

    img_lats, aud_lats, vid_lats = [], [], []
    for _ in range(3):
        t = time.perf_counter(); model.encode([{"image": img_p}], normalize_embeddings=True); torch.cuda.synchronize(); img_lats.append((time.perf_counter() - t) * 1000.0)
        t = time.perf_counter(); model.encode([{"audio": aud_p}], normalize_embeddings=True); torch.cuda.synchronize(); aud_lats.append((time.perf_counter() - t) * 1000.0)
        t = time.perf_counter(); model.encode([{"video": vid_f}], normalize_embeddings=True); torch.cuda.synchronize(); vid_lats.append((time.perf_counter() - t) * 1000.0)

    gpu_peak = _gpu_stats()
    torch_max_vram = round(torch.cuda.max_memory_allocated() / 1048576, 2)
    rss_peak = round(proc.memory_info().rss / 1048576, 2)
    ram_during = _avail_ram_mb()

    # Unload & verify VRAM release
    del model
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(0.4)
    gpu_after = _gpu_stats()

    s_txt = sorted(txt_lats)
    res = {
        "stage": "stage2_gpu_cuda_bf16_740m",
        "device": "cuda",
        "dtype": "bfloat16",
        "load_time_s": load_s,
        "rss_idle_mb": rss_idle,
        "rss_peak_mb": rss_peak,
        "sys_ram_before_avail_mb": ram_before,
        "sys_ram_during_avail_mb": ram_during,
        "vram_before_mb": gpu_before["used_mb"],
        "vram_idle_mb": gpu_idle["used_mb"],
        "vram_peak_mb": gpu_peak["used_mb"],
        "vram_after_unload_mb": gpu_after["used_mb"],
        "torch_vram_max_alloc_mb": torch_max_vram,
        "latency_ms": {
            "text_cold_ms": txt_cold_ms,
            "text_warm_p50_ms": round(statistics.median(s_txt), 2),
            "text_warm_p95_ms": round(s_txt[int(len(s_txt) * 0.95)], 2),
            "image_warm_p50_ms": round(statistics.median(img_lats), 2),
            "audio_warm_8s_p50_ms": round(statistics.median(aud_lats), 2),
            "video_warm_7frames_p50_ms": round(statistics.median(vid_lats), 2),
        },
        "batch_32_texts_ms": batch_32_ms,
        "batch_32_throughput_docs_per_s": round(32.0 / max(0.001, batch_32_ms / 1000.0), 2),
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"STAGE2_GPU_OK: load={load_s}s VRAM_idle={gpu_idle['used_mb']}MiB VRAM_peak={gpu_peak['used_mb']}MiB "
        f"VRAM_after={gpu_after['used_mb']}MiB txt_P50={res['latency_ms']['text_warm_p50_ms']}ms "
        f"img_P50={res['latency_ms']['image_warm_p50_ms']}ms aud_P50={res['latency_ms']['audio_warm_8s_p50_ms']}ms "
        f"vid_P50={res['latency_ms']['video_warm_7frames_p50_ms']}ms",
        flush=True,
    )


def _run_coresidency_worker(mode: str, qwen_port: int, out_file: Path) -> None:
    """Run one safety-gated co-residency worker while Qwen3.5-4B is active on qwen_port."""
    import torch
    from sentence_transformers import SentenceTransformer

    manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    ds = EXP_DIR / "datasets"
    proc = psutil.Process()

    specs = {
        "co_270m_cpu_bf16": {"device": "cpu", "cfg": {"vision_config": None, "audio_config": None}, "min_vram": 0.0, "min_ram": 1000.0, "multimodal": False},
        "co_270m_cuda_bf16": {"device": "cuda", "cfg": {"vision_config": None, "audio_config": None}, "min_vram": 900.0, "min_ram": 750.0, "multimodal": False},
        "co_740m_cuda_bf16": {"device": "cuda", "cfg": {}, "min_vram": 2100.0, "min_ram": 900.0, "multimodal": True},
        "co_740m_cpu_bf16": {"device": "cpu", "cfg": {}, "min_vram": 0.0, "min_ram": 2400.0, "multimodal": True},
    }
    sp = specs[mode]
    gpu_pre = _gpu_stats()
    ram_pre = _avail_ram_mb()

    if sp["device"] == "cuda" and gpu_pre["free_mb"] < sp["min_vram"]:
        res = {
            "mode": mode, "status": "aborted_safety_guard",
            "reason": f"free_vram {gpu_pre['free_mb']} MiB < guard {sp['min_vram']} MiB",
            "gpu_pre": gpu_pre, "ram_pre_avail_mb": ram_pre,
        }
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"CORESIDENCY {mode}: ABORTED ({res['reason']})", flush=True)
        return

    if ram_pre < sp["min_ram"]:
        res = {
            "mode": mode, "status": "aborted_safety_guard",
            "reason": f"free_ram {ram_pre} MiB < guard {sp['min_ram']} MiB",
            "gpu_pre": gpu_pre, "ram_pre_avail_mb": ram_pre,
        }
        out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"CORESIDENCY {mode}: ABORTED ({res['reason']})", flush=True)
        return

    try:
        t0 = time.perf_counter()
        kw: dict[str, Any] = {"device": sp["device"], "local_files_only": True, "model_kwargs": {"dtype": torch.bfloat16}}
        if sp["cfg"]:
            kw["config_kwargs"] = sp["cfg"]
        model = SentenceTransformer(manifest["local_dir"], **kw)
        if sp["device"] == "cuda":
            torch.cuda.synchronize()
        load_s = round(time.perf_counter() - t0, 3)

        # Embed query (and 1 image if multimodal)
        te = time.perf_counter()
        _ = model.encode(["Apa yang kamu ingat tentang proyek hybrid RAG lokal?"], prompt_name="SearchQuery", normalize_embeddings=True)
        if sp["multimodal"]:
            _ = model.encode([{"image": str(ds / "images" / "img_rag_architecture.png")}], normalize_embeddings=True)
        if sp["device"] == "cuda":
            torch.cuda.synchronize()
        emb_ms = round((time.perf_counter() - te) * 1000.0, 2)

        gpu_peak = _gpu_stats()
        ram_min = _avail_ram_mb()
        rss_peak = round(proc.memory_info().rss / 1048576, 2)

        # Live Qwen3.5-4B inference WHILE EmbeddingGemma 2 stays loaded!
        qwen_live = _probe_qwen_chat(qwen_port, "Sebutkan dua manfaat utama pencarian hybrid lokal.")
        gpu_after_qwen = _gpu_stats()
        ram_after_qwen = _avail_ram_mb()

        res = {
            "mode": mode,
            "status": "passed" if qwen_live.get("ok") else "qwen_inference_failed",
            "device": sp["device"],
            "load_time_s": load_s,
            "embed_op_ms": emb_ms,
            "worker_rss_peak_mb": rss_peak,
            "gpu_pre": gpu_pre,
            "gpu_peak": gpu_peak,
            "gpu_after_qwen": gpu_after_qwen,
            "ram_pre_avail_mb": ram_pre,
            "ram_min_avail_mb": min(ram_min, ram_after_qwen),
            "qwen_concurrent_check": qwen_live,
        }
        del model
        gc.collect()
        if sp["device"] == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:
        res = {
            "mode": mode,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "gpu_pre": gpu_pre,
            "ram_pre_avail_mb": ram_pre,
        }

    out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"CORESIDENCY {mode}: status={res['status']} VRAM_peak={res.get('gpu_peak', {}).get('used_mb')}MiB "
        f"VRAM_free_min={res.get('gpu_peak', {}).get('free_mb')}MiB RAM_min_avail={res.get('ram_min_avail_mb')}MiB "
        f"qwen_ok={res.get('qwen_concurrent_check', {}).get('ok')}",
        flush=True,
    )


def _run_orchestrator(*, stage3_only: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())

    if stage3_only and OUT_JSON.is_file():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        stage1 = prev["stage1_cpu_only_all_modalities"]
        stage2 = prev["stage2_gpu_standalone"]
    else:
        # Stage 1: CPU-only (with CUDA_VISIBLE_DEVICES="" to prove 0.0 MiB VRAM)
        print("\n=== Stage 1: CPU-Only 740M BF16 All 4 Modalities ===", flush=True)
        s1_out = OUT_DIR / "_tmp_s1.json"
        env_cpu = os.environ.copy()
        env_cpu["CUDA_VISIBLE_DEVICES"] = ""
        r1 = subprocess.run([sys.executable, script, "--stage", "stage1", "--out", str(s1_out)], env=env_cpu, check=False)
        if r1.returncode != 0:
            raise RuntimeError(f"Stage 1 failed rc={r1.returncode}")
        stage1 = json.loads(s1_out.read_text(encoding="utf-8"))
        s1_out.unlink(missing_ok=True)

        # Stage 2: GPU CUDA BF16 standalone
        print("\n=== Stage 2: GPU CUDA BF16 740M Standalone ===", flush=True)
        s2_out = OUT_DIR / "_tmp_s2.json"
        r2 = subprocess.run([sys.executable, script, "--stage", "stage2", "--out", str(s2_out)], check=False)
        if r2.returncode != 0:
            raise RuntimeError(f"Stage 2 failed rc={r2.returncode}")
        stage2 = json.loads(s2_out.read_text(encoding="utf-8"))
        s2_out.unlink(missing_ok=True)

    # Stage 3: Safe Live Co-Residency with Qwen3.5-4B Q4_K_M
    print("\n=== Stage 3: Co-Residency with Production Qwen3.5-4B Q4_K_M ===", flush=True)
    existing_llama = [p.info for p in psutil.process_iter(["pid", "name"]) if (p.info.get("name") or "").lower() == "llama-server.exe"]
    stage3: dict[str, Any] = {
        "existing_llama_server_processes_detected": len(existing_llama),
        "qwen_model": str(QWEN4B_GGUF),
        "tests": [],
    }
    if existing_llama:
        stage3["note"] = "Existing llama-server.exe process detected; skipped spawning duplicate Qwen server to avoid disrupting active app."
    elif not LLAMA_SERVER_BIN.is_file() or not QWEN4B_GGUF.is_file():
        stage3["note"] = "llama-server.exe or Qwen3.5-4B GGUF not found; co-residency skipped."
    else:
        gpu_pre_qwen = _gpu_stats()
        ram_pre_qwen = _avail_ram_mb()
        cmd = [
            str(LLAMA_SERVER_BIN),
            "-m", str(QWEN4B_GGUF),
            "--host", "127.0.0.1",
            "--port", str(CO_PORT),
            "-c", "4096",
            "-ngl", "99",
            "-np", "1",
            "--no-webui",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        qproc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags)
        try:
            ready = False
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                if qproc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{CO_PORT}/health", timeout=1.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.3)

            if not ready:
                stage3["note"] = f"Qwen3.5-4B test server failed to become ready (rc={qproc.poll()})."
            else:
                q_warm = _probe_qwen_chat(CO_PORT, "Halo, sebutkan 1 kalimat bahwa kamu siap.")
                gpu_with_qwen = _gpu_stats()
                ram_with_qwen = _avail_ram_mb()
                qwen_rss = round(psutil.Process(qproc.pid).memory_info().rss / 1048576, 2)
                stage3["qwen_baseline"] = {
                    "ready": True,
                    "qwen_warmup_check": q_warm,
                    "qwen_rss_mb": qwen_rss,
                    "gpu_before_qwen": gpu_pre_qwen,
                    "gpu_with_qwen_loaded": gpu_with_qwen,
                    "ram_before_qwen_avail_mb": ram_pre_qwen,
                    "ram_with_qwen_avail_mb": ram_with_qwen,
                }
                print(
                    f"  Qwen3.5-4B ready: VRAM={gpu_with_qwen['used_mb']}MiB (free={gpu_with_qwen['free_mb']}MiB) "
                    f"RAM_avail={ram_with_qwen}MiB warm_ok={q_warm.get('ok')}",
                    flush=True,
                )

                for mode in ["co_270m_cpu_bf16", "co_270m_cuda_bf16", "co_740m_cuda_bf16", "co_740m_cpu_bf16"]:
                    co_out = OUT_DIR / f"_tmp_{mode}.json"
                    co_env = os.environ.copy()
                    if "cpu" in mode:
                        co_env["CUDA_VISIBLE_DEVICES"] = ""
                    subprocess.run(
                        [sys.executable, script, "--stage", mode, "--qwen-port", str(CO_PORT), "--out", str(co_out)],
                        env=co_env,
                        check=False,
                    )
                    if co_out.is_file():
                        stage3["tests"].append(json.loads(co_out.read_text(encoding="utf-8")))
                        co_out.unlink(missing_ok=True)
                    else:
                        stage3["tests"].append({"mode": mode, "status": "subprocess_crashed_or_oom"})
                    time.sleep(1.0)
        finally:
            if qproc.poll() is None:
                qproc.terminate()
                try:
                    qproc.wait(timeout=8.0)
                except Exception:
                    qproc.kill()
                    qproc.wait(timeout=3.0)
            time.sleep(0.5)
            stage3["gpu_after_qwen_cleanup"] = _gpu_stats()

    final = {
        "benchmark": "M6.1.1-Benchmark-C-Memory-Performance-CoResidency",
        "host": {
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "cpu_physical": psutil.cpu_count(logical=False),
            "cpu_logical": psutil.cpu_count(logical=True),
            "gpu_total_mb": _gpu_stats()["total_mb"],
        },
        "stage1_cpu_only_all_modalities": stage1,
        "stage2_gpu_standalone": stage2,
        "stage3_qwen35_4b_coresidency": stage3,
    }
    OUT_JSON.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBENCHMARK_C_SAVED: {OUT_JSON}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, default=None)
    p.add_argument("--qwen-port", type=int, default=CO_PORT)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    if args.stage == "stage1":
        _run_stage1_cpu_all_modalities(Path(args.out))
    elif args.stage == "stage2":
        _run_stage2_gpu_profile(Path(args.out))
    elif args.stage == "stage3_only":
        _run_orchestrator(stage3_only=True)
    elif args.stage and args.stage.startswith("co_"):
        _run_coresidency_worker(args.stage, args.qwen_port, Path(args.out))
    else:
        _run_orchestrator(stage3_only=False)


if __name__ == "__main__":
    main()
