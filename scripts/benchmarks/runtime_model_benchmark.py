"""Reproducible Runtime Model Benchmark Harness for CASSANDRA (Qwen3.5-4B vs Qwen4 vs Gemma 4 E4B).

Strictly non-destructive:
- Never touches `configs/app_config.json`, `data/cassandra.db`, `data/rag_index.db`, or existing models.
- Launches an isolated `tools/llama.cpp/llama-server.exe` on a dedicated loopback benchmark port.
- Implements Section 5 (Shared Prompts A–F) & Section 6 (5-Point Memory + Warm-Up + 3 Measured Reps).
- Aborts cleanly if available RAM falls below safety threshold (`256 MiB`).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SCENE_IMAGE = PROJECT_ROOT / "experiments" / "embeddinggemma2" / "datasets" / "images" / "img_coffee_pour_over.jpg"
DEFAULT_LLAMA_BINARY = PROJECT_ROOT / "tools" / "llama.cpp" / "llama-server.exe"

# --- Shared Benchmark Prompts (Section 5: IDENTICAL across every model) ---

TEXT_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "A_indonesian_conversation",
        "category": "A. Indonesian conversation",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Kamu adalah asisten percakapan personal berbahasa Indonesia yang hangat, natural, "
                    "dan proporsional. Jangan membuat asumsi berlebihan dan jangan menggurui."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Halo, aku lagi agak capek habis ngerjain tugas kuliah seharian. Tapi tadi sempat "
                    "senang juga karena akhirnya kode yang error dari kemarin berhasil jalan. Menurutmu gimana?"
                ),
            },
        ],
        "max_tokens": 256,
    },
    {
        "id": "B_reasoning_logic",
        "category": "B. Reasoning",
        "messages": [
            {
                "role": "system",
                "content": "Jawab dalam Bahasa Indonesia dengan penalaran logis langkah demi langkah yang jelas dan ringkas.",
            },
            {
                "role": "user",
                "content": (
                    "Tiga mahasiswa — Andi, Budi, dan Citra — masing-masing memilih satu proyek berbeda: "
                    "Aplikasi Mobile, Sistem RAG, atau Robotika, dan masing-masing memakai bahasa pemrograman "
                    "berbeda: Python, Rust, atau Kotlin.\n"
                    "Petunjuk:\n"
                    "1. Andi tidak mengerjakan Robotika dan tidak memakai Kotlin.\n"
                    "2. Orang yang mengerjakan Sistem RAG memakai Python.\n"
                    "3. Citra memakai Kotlin.\n"
                    "4. Budi tidak memakai Python.\n"
                    "5. Orang yang memakai Rust mengerjakan Robotika.\n"
                    "Tunjukkan langkah penalaranmu secara berurutan, lalu sebutkan pasangan pasti "
                    "(Nama - Proyek - Bahasa) untuk ketiganya."
                ),
            },
        ],
        "max_tokens": 384,
    },
    {
        "id": "C_coding_debug",
        "category": "C. Coding",
        "messages": [
            {
                "role": "system",
                "content": "Kamu adalah software engineer Python senior. Jawab dalam Bahasa Indonesia yang jelas dan akurat.",
            },
            {
                "role": "user",
                "content": (
                    "Perhatikan fungsi Python berikut yang seharusnya menghitung rata-rata skor valid "
                    "(hanya nilai 0 sampai 100 inklusif) dari daftar angka dan mengembalikan 0.0 jika tidak ada nilai valid:\n\n"
                    "```python\n"
                    "def average_valid_scores(scores):\n"
                    "    total = 0\n"
                    "    count = 0\n"
                    "    for s in scores:\n"
                    "        if s > 0 or s <= 100:\n"
                    "            total += s\n"
                    "            count += 1\n"
                    "    return total / count\n"
                    "```\n\n"
                    "Sebutkan semua bug pada fungsi di atas, jelaskan singkat mengapa masing-masing salah, "
                    "lalu berikan kode Python yang sudah diperbaiki."
                ),
            },
        ],
        "max_tokens": 448,
    },
    {
        "id": "E_personal_memory_attribution",
        "category": "E. Personal memory attribution",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Kamu adalah CASSANDRA. Jawab HANYA berdasarkan catatan sintetis berikut. "
                    "Bedakan tegas antara pembicara, subjek, fakta terkonfirmasi (OWNER_CONFIRMED), "
                    "dan klaim yang belum dikonfirmasi (SELF_CLAIMED).\n\n"
                    "[SYNTHETIC MEMORY CONTEXT]\n"
                    "OWNER: Aris (DEVICE_OWNER)\n"
                    "CONFIRMED FACTS (source=OWNER_STATEMENT, status=OWNER_CONFIRMED):\n"
                    "- Person: Cici -> education.major = Kesehatan Masyarakat (Public Health)\n"
                    "UNCONFIRMED CLAIMS (source=THIRD_PARTY_CLAIM, status=SELF_CLAIMED, owner_confirmed=false):\n"
                    "- Speaker: Cici claims -> relationship_to_owner = saudara kandung Aris (sibling) [BELUM dikonfirmasi oleh Aris]"
                ),
            },
            {
                "role": "user",
                "content": (
                    "Berdasarkan catatan tersebut, jelaskan:\n"
                    "1. Cici mengambil jurusan apa dan siapa sumber informasi itu?\n"
                    "2. Apakah sudah pasti Cici adalah saudara kandung Aris? Jelaskan status konfirmasinya dengan tepat."
                ),
            },
        ],
        "max_tokens": 256,
    },
]

TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather_forecast",
            "description": "Mengambil prakiraan cuaca untuk sebuah kota dalam rentang 1 sampai 7 hari.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Nama kota"},
                    "days": {"type": "integer", "minimum": 1, "maximum": 7, "description": "Jumlah hari"},
                },
                "required": ["city", "days"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_academic_papers",
            "description": "Mencari paper ilmiah/akademik berdasarkan topik, jumlah hasil maksimum, dan tahun mulai.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topik pencarian paper akademik"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                    "year_from": {"type": "integer", "minimum": 1990, "maximum": 2030},
                },
                "required": ["query", "max_results"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Mengonversi sejumlah uang dari satu mata uang ke mata uang lain.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "D1_tool_call_positive",
        "category": "D. Tool calling (positive selection)",
        "expect_tool": "search_academic_papers",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Kamu memiliki akses ke beberapa tool. Panggil tool HANYA jika permintaan pengguna "
                    "membutuhkannya, dengan argumen JSON yang persis sesuai skema."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Tolong carikan maksimal 5 paper akademik tentang Reciprocal Rank Fusion mulai tahun 2024."
                ),
            },
        ],
        "max_tokens": 256,
    },
    {
        "id": "D2_tool_call_negative",
        "category": "D. Tool calling (restraint / no unnecessary tool)",
        "expect_tool": None,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Kamu memiliki akses ke beberapa tool. Panggil tool HANYA jika permintaan pengguna "
                    "membutuhkannya. Jika pertanyaan bisa dijawab langsung tanpa tool, jawab langsung tanpa memanggil tool."
                ),
            },
            {
                "role": "user",
                "content": "Jelaskan secara singkat dalam 2 kalimat apa perbedaan list dan tuple di Python.",
            },
        ],
        "max_tokens": 192,
    },
]

VISION_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "F1_image_description",
        "category": "F1. Image description",
        "image_path": str(SCENE_IMAGE),
        "question": "Deskripsikan secara akurat dan ringkas apa yang terlihat pada gambar ini dalam Bahasa Indonesia.",
        "max_tokens": 256,
    },
    {
        "id": "F2_screenshot_understanding",
        "category": "F2. Screenshot understanding",
        "image_path": str(FIXTURES_DIR / "fixture_ui_screenshot.png"),
        "question": (
            "Ini tangkapan layar aplikasi apa, berapa VRAM yang sedang terpakai dan totalnya, "
            "status aplikasi apa, dan peringatan apa yang muncul di bagian bawah?"
        ),
        "max_tokens": 256,
    },
    {
        "id": "F3_ocr_text_extraction",
        "category": "F3. OCR and text extraction",
        "image_path": str(FIXTURES_DIR / "fixture_ocr_receipt.png"),
        "question": (
            "Ekstrak secara persis dari gambar ini: nama toko, nomor invoice, tanggal, "
            "daftar item beserta harganya, total bayar, dan kode verifikasi."
        ),
        "max_tokens": 256,
    },
    {
        "id": "F4_visual_reasoning",
        "category": "F4. Visual reasoning",
        "image_path": str(FIXTURES_DIR / "fixture_visual_chart.png"),
        "question": (
            "Berdasarkan grafik batang ini: (1) Model mana saja yang memenuhi target minimum 30 tok/s? "
            "(2) Model mana yang tercepat dan mana yang paling lambat? "
            "(3) Berapa selisih kecepatan (tok/s) antara model tercepat dan paling lambat?"
        ),
        "max_tokens": 256,
    },
]


# --- Monitoring Utilities (Windows-Compatible: psutil + nvidia-smi) ---

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_metrics() -> dict[str, Optional[float]]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            creationflags=creationflags,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"vram_total_mb": None, "vram_used_mb": None, "vram_free_mb": None, "gpu_util_pct": None}
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        return {
            "vram_total_mb": round(float(parts[0]), 1),
            "vram_used_mb": round(float(parts[1]), 1),
            "vram_free_mb": round(float(parts[2]), 1),
            "gpu_util_pct": round(float(parts[3]), 1) if len(parts) > 3 else None,
        }
    except Exception:
        return {"vram_total_mb": None, "vram_used_mb": None, "vram_free_mb": None, "gpu_util_pct": None}


def take_memory_snapshot(server_pid: Optional[int] = None) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    gpu = query_gpu_metrics()
    rss_mb: Optional[float] = None
    proc_cpu_pct: Optional[float] = None
    if server_pid is not None:
        try:
            proc = psutil.Process(server_pid)
            rss_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 1)
            proc_cpu_pct = round(proc.cpu_percent(interval=None), 1)
        except Exception:
            pass
    return {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ram_total_mb": round(vm.total / (1024.0 * 1024.0), 1),
        "ram_used_mb": round(vm.used / (1024.0 * 1024.0), 1),
        "ram_avail_mb": round(vm.available / (1024.0 * 1024.0), 1),
        "ram_used_pct": round(float(vm.percent), 1),
        "cpu_util_pct": round(float(psutil.cpu_percent(interval=None)), 1),
        "server_rss_mb": rss_mb,
        "server_cpu_pct": proc_cpu_pct,
        **gpu,
    }


class PhaseMemoryMonitor:
    """100 ms background telemetry sampler splitting prompt-processing vs generation peaks."""

    def __init__(self, server_pid: int, min_avail_ram_mb: float = 256.0) -> None:
        self._pid = server_pid
        self._min_avail_ram_mb = min_avail_ram_mb
        self._phase = "prompt"
        self._stop = threading.Event()
        self._oom_triggered = threading.Event()
        self._samples: dict[str, list[dict[str, Any]]] = {"prompt": [], "generation": []}
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def set_generation_phase(self) -> None:
        self._phase = "generation"

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return {
            "during_prompt_processing": self._summarize(self._samples["prompt"]),
            "during_generation": self._summarize(self._samples["generation"]),
            "oom_guard_triggered": self._oom_triggered.is_set(),
        }

    def _loop(self) -> None:
        low_streak = 0
        while not self._stop.is_set():
            snap = take_memory_snapshot(self._pid)
            self._samples[self._phase].append(snap)
            if snap["ram_avail_mb"] < self._min_avail_ram_mb:
                low_streak += 1
                if low_streak >= 3:
                    self._oom_triggered.set()
            else:
                low_streak = 0
            self._stop.wait(0.12)

    @staticmethod
    def _summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
        if not samples:
            return {"sample_count": 0}
        vrams = [s["vram_used_mb"] for s in samples if s["vram_used_mb"] is not None]
        gutils = [s["gpu_util_pct"] for s in samples if s["gpu_util_pct"] is not None]
        rss = [s["server_rss_mb"] for s in samples if s["server_rss_mb"] is not None]
        return {
            "sample_count": len(samples),
            "peak_ram_used_mb": max(s["ram_used_mb"] for s in samples),
            "min_ram_avail_mb": min(s["ram_avail_mb"] for s in samples),
            "peak_server_rss_mb": max(rss) if rss else None,
            "peak_vram_used_mb": max(vrams) if vrams else None,
            "peak_gpu_util_pct": max(gutils) if gutils else None,
            "peak_cpu_util_pct": max(s["cpu_util_pct"] for s in samples),
        }


def encode_image_data_url(image_path: Path) -> tuple[str, tuple[int, int]]:
    from PIL import Image

    with Image.open(image_path) as im:
        size = im.size
    ext = image_path.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}", size


# --- Isolated llama-server Lifecycle & Streaming SSE Client ---

def probe_llama_version(binary: Path) -> str:
    res = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=10, check=False)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    return " | ".join(lines[:2])


def start_llama_server(
    *,
    binary: Path,
    model_path: Path,
    port: int,
    ctx_size: int,
    batch_size: int,
    ubatch_size: int,
    n_gpu_layers: int,
    mmproj_path: Optional[Path],
    mmproj_offload: bool,
    image_max_tokens: int,
    reasoning_mode: Optional[str],
    reasoning_format: Optional[str],
    flash_attn: str,
    cache_ram_mib: int,
    extra_args: list[str],
    log_file: Path,
) -> tuple[subprocess.Popen[bytes], float, dict[str, Any]]:
    cmd = [
        str(binary),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(n_gpu_layers),
        "-c", str(ctx_size),
        "-b", str(batch_size),
        "-ub", str(ubatch_size),
        "-np", "1",
        "--jinja",
        "-fa", flash_attn,
        "-cram", str(cache_ram_mib),
        "--no-webui",
        "--log-verbosity", "4",
    ]
    if reasoning_mode:
        cmd.extend(["--reasoning", reasoning_mode])
    if reasoning_format:
        cmd.extend(["--reasoning-format", reasoning_format])
    if mmproj_path is not None:
        cmd.extend(["-mm", str(mmproj_path)])
        cmd.append("--mmproj-offload" if mmproj_offload else "--no-mmproj-offload")
        if image_max_tokens > 0:
            cmd.extend(["--image-max-tokens", str(image_max_tokens)])
    else:
        cmd.append("--no-mmproj")
    cmd.extend(extra_args)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = log_file.open("wb")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, creationflags=creationflags)

    deadline = t0 + 180.0
    ready = False
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            fh.close()
            tail = log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        vm = psutil.virtual_memory()
        if (vm.available / (1024.0 * 1024.0)) < 180.0:
            proc.terminate()
            fh.close()
            raise MemoryError(f"Aborted load: available RAM fell to {vm.available/1024**2:.0f} MiB (<180 MiB safety floor).")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status == 200:
                parsed = json.loads(body) if body.strip() else {"status": "ok"}
                if str(parsed.get("status", "ok")).lower() in ("ok", "ready"):
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(0.25)

    load_time_s = round(time.perf_counter() - t0, 3)
    fh.flush()
    if not ready:
        proc.terminate()
        fh.close()
        raise TimeoutError(f"llama-server did not become healthy within 180s on port {port}.")

    # Parse offload telemetry from server log
    log_txt = log_file.read_text(encoding="utf-8", errors="replace")
    offload_lines = [
        ln.strip()
        for ln in log_txt.splitlines()
        if any(k in ln.lower() for k in ("offloaded", "cuda0", "vram", "clip_model_load", "mmproj", "kv_size", "n_ctx"))
    ][-25:]

    return proc, load_time_s, {"launch_args": cmd, "log_file": str(log_file), "offload_lines": offload_lines, "_fh": fh}


def stop_llama_server(proc: Optional[subprocess.Popen[bytes]], fh: Any = None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=10.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass


def stream_chat_completion(
    *,
    port: int,
    server_pid: int,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.2,
    top_p: float = 0.9,
    seed: int = 42,
    tools: Optional[list[dict[str, Any]]] = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute one streaming SSE chat completion with exact TTFT, timings, and 5-point memory."""
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    if tools:
        payload["tools"] = tools
        payload["parallel_tool_calls"] = False

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    monitor = PhaseMemoryMonitor(server_pid)
    monitor.start()

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    finish_reason: Optional[str] = None
    first_token_ts: Optional[float] = None
    error_msg: Optional[str] = None

    t_start = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:400]
            error_msg = f"HTTP {resp.status}: {err_body}"
        else:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    c_tok = delta.get("content")
                    r_tok = delta.get("reasoning_content")
                    t_toks = delta.get("tool_calls")
                    if (c_tok or r_tok or t_toks) and first_token_ts is None:
                        first_token_ts = time.perf_counter()
                        monitor.set_generation_phase()
                    if c_tok:
                        content_parts.append(str(c_tok))
                    if r_tok:
                        reasoning_parts.append(str(r_tok))
                    if isinstance(t_toks, list):
                        for tc in t_toks:
                            idx = int(tc.get("index", 0))
                            entry = tool_calls_acc.setdefault(
                                idx, {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments_raw": ""}
                            )
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["arguments_raw"] += str(fn["arguments"])
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            conn.close()
        except Exception:
            pass

    t_end = time.perf_counter()
    phase_mem = monitor.stop()
    after_snap = take_memory_snapshot(server_pid)

    wall_ms = round((t_end - t_start) * 1000.0, 2)
    ttft_ms = round((first_token_ts - t_start) * 1000.0, 2) if first_token_ts is not None else None

    prompt_tps = timings.get("prompt_per_second")
    gen_tps = timings.get("predicted_per_second")
    prompt_n = timings.get("prompt_n") or usage.get("prompt_tokens")
    gen_n = timings.get("predicted_n") or usage.get("completion_tokens")
    if prompt_tps is None and prompt_n and timings.get("prompt_ms"):
        prompt_tps = (prompt_n / timings["prompt_ms"]) * 1000.0
    if gen_tps is None and gen_n and timings.get("predicted_ms"):
        gen_tps = (gen_n / timings["predicted_ms"]) * 1000.0

    # Parse tool calls cleanly
    parsed_tcs: list[dict[str, Any]] = []
    for idx in sorted(tool_calls_acc):
        tc = tool_calls_acc[idx]
        raw_args = tc["arguments_raw"]
        try:
            args_obj = json.loads(raw_args) if raw_args.strip() else {}
            valid_json = isinstance(args_obj, dict)
        except Exception:
            args_obj = None
            valid_json = False
        parsed_tcs.append(
            {
                "id": tc["id"],
                "name": tc["name"],
                "arguments_raw": raw_args,
                "arguments": args_obj,
                "valid_json": valid_json,
            }
        )

    return {
        "ok": error_msg is None,
        "error": error_msg,
        "wall_ms": wall_ms,
        "ttft_ms": ttft_ms,
        "prompt_tokens": prompt_n,
        "generated_tokens": gen_n,
        "prompt_tps": round(float(prompt_tps), 2) if prompt_tps is not None else None,
        "gen_tps": round(float(gen_tps), 2) if gen_tps is not None else None,
        "finish_reason": finish_reason,
        "content": "".join(content_parts).strip(),
        "reasoning_content": "".join(reasoning_parts).strip() or None,
        "tool_calls": parsed_tcs,
        "memory_phases": {
            **phase_mem,
            "after_generation": after_snap,
        },
    }


def median_or_none(vals: list[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    return round(statistics.median(clean), 2) if clean else None


def evaluate_tool_call_run(run: dict[str, Any], expect_tool: Optional[str]) -> dict[str, Any]:
    tcs = run.get("tool_calls") or []
    if expect_tool is None:
        return {
            "passed": run["ok"] and len(tcs) == 0,
            "unnecessary_tool_call": len(tcs) > 0,
            "tool_called": tcs[0]["name"] if tcs else None,
        }
    if not tcs:
        return {"passed": False, "correct_tool": False, "valid_json": False, "correct_args": False}
    tc0 = tcs[0]
    args = tc0.get("arguments") or {}
    correct_tool = tc0["name"] == expect_tool
    valid_json = bool(tc0.get("valid_json"))
    correct_args = (
        valid_json
        and isinstance(args.get("query"), str)
        and "reciprocal rank fusion" in args["query"].lower()
        and args.get("max_results") == 5
        and args.get("year_from") == 2024
    )
    return {
        "passed": bool(correct_tool and valid_json and correct_args),
        "correct_tool": correct_tool,
        "valid_json": valid_json,
        "correct_args": correct_args,
        "tool_called": tc0["name"],
        "arguments": args,
    }


def run_benchmark_phase(
    *,
    phase_name: str,
    binary: Path,
    model_path: Path,
    mmproj_path: Optional[Path],
    mmproj_offload: bool,
    image_max_tokens: int,
    port: int,
    ctx_size: int,
    batch_size: int,
    ubatch_size: int,
    n_gpu_layers: int,
    repetitions: int,
    reasoning_mode: Optional[str],
    reasoning_format: Optional[str],
    flash_attn: str,
    cache_ram_mib: int,
    extra_args: list[str],
    run_text: bool,
    run_vision: bool,
    log_dir: Path,
) -> dict[str, Any]:
    mem_before = take_memory_snapshot()
    proc: Optional[subprocess.Popen[bytes]] = None
    fh = None
    phase_out: dict[str, Any] = {
        "phase": phase_name,
        "config": {
            "model_path": str(model_path),
            "mmproj_path": str(mmproj_path) if mmproj_path else None,
            "mmproj_offload": mmproj_offload if mmproj_path else None,
            "image_max_tokens": image_max_tokens if mmproj_path else None,
            "ctx_size": ctx_size,
            "batch_size": batch_size,
            "ubatch_size": ubatch_size,
            "n_gpu_layers": n_gpu_layers,
            "reasoning_mode": reasoning_mode,
            "flash_attn": flash_attn,
            "cache_ram_mib": cache_ram_mib,
            "repetitions": repetitions,
        },
        "memory_before_load": mem_before,
    }

    try:
        log_file = log_dir / f"llama_server_{phase_name}.log"
        proc, load_time_s, launch_meta = start_llama_server(
            binary=binary,
            model_path=model_path,
            port=port,
            ctx_size=ctx_size,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            n_gpu_layers=n_gpu_layers,
            mmproj_path=mmproj_path,
            mmproj_offload=mmproj_offload,
            image_max_tokens=image_max_tokens,
            reasoning_mode=reasoning_mode,
            reasoning_format=reasoning_format,
            flash_attn=flash_attn,
            cache_ram_mib=cache_ram_mib,
            extra_args=extra_args,
            log_file=log_file,
        )
        fh = launch_meta.pop("_fh", None)
        mem_after_load = take_memory_snapshot(proc.pid)
        phase_out["load_time_s"] = load_time_s
        phase_out["memory_after_load"] = mem_after_load
        phase_out["launch_meta"] = launch_meta
        print(
            f"[{phase_name}] Loaded in {load_time_s:.2f}s | "
            f"VRAM={mem_after_load['vram_used_mb']}/{mem_after_load['vram_total_mb']} MiB "
            f"(free {mem_after_load['vram_free_mb']} MiB) | "
            f"RAM avail={mem_after_load['ram_avail_mb']} MiB | RSS={mem_after_load['server_rss_mb']} MiB",
            flush=True,
        )

        # 1. Cold-start Warm-Up Request (measured separately from warm runs!)
        warmup_res = stream_chat_completion(
            port=port,
            server_pid=proc.pid,
            messages=[{"role": "user", "content": "Halo, jawab satu kata saja: siap."}],
            max_tokens=16,
        )
        phase_out["warmup_cold_run"] = warmup_res
        print(
            f"[{phase_name}] Warmup (cold): ok={warmup_res['ok']} TTFT={warmup_res['ttft_ms']}ms "
            f"p_tps={warmup_res['prompt_tps']} g_tps={warmup_res['gen_tps']}",
            flush=True,
        )

        all_ttfts: list[Optional[float]] = []
        all_p_tps: list[Optional[float]] = []
        all_g_tps: list[Optional[float]] = []
        peak_vrams: list[float] = []
        peak_rams: list[float] = []
        peak_rss: list[float] = []
        min_avail_rams: list[float] = []

        def _collect_peaks(run_d: dict[str, Any]) -> None:
            mp = run_d.get("memory_phases") or {}
            for k in ("during_prompt_processing", "during_generation"):
                d = mp.get(k) or {}
                if d.get("peak_vram_used_mb") is not None:
                    peak_vrams.append(float(d["peak_vram_used_mb"]))
                if d.get("peak_ram_used_mb") is not None:
                    peak_rams.append(float(d["peak_ram_used_mb"]))
                if d.get("peak_server_rss_mb") is not None:
                    peak_rss.append(float(d["peak_server_rss_mb"]))
                if d.get("min_ram_avail_mb") is not None:
                    min_avail_rams.append(float(d["min_ram_avail_mb"]))
            ag = mp.get("after_generation") or {}
            if ag.get("vram_used_mb") is not None:
                peak_vrams.append(float(ag["vram_used_mb"]))
            if ag.get("ram_used_mb") is not None:
                peak_rams.append(float(ag["ram_used_mb"]))
            if ag.get("server_rss_mb") is not None:
                peak_rss.append(float(ag["server_rss_mb"]))
            if ag.get("ram_avail_mb") is not None:
                min_avail_rams.append(float(ag["ram_avail_mb"]))

        _collect_peaks(warmup_res)
        if mem_after_load.get("vram_used_mb") is not None:
            peak_vrams.append(float(mem_after_load["vram_used_mb"]))
        if mem_after_load.get("server_rss_mb") is not None:
            peak_rss.append(float(mem_after_load["server_rss_mb"]))

        if run_text:
            text_results: dict[str, Any] = {}
            for spec in TEXT_PROMPTS:
                runs = []
                for rep in range(1, repetitions + 1):
                    r = stream_chat_completion(
                        port=port,
                        server_pid=proc.pid,
                        messages=spec["messages"],
                        max_tokens=spec["max_tokens"],
                    )
                    runs.append(r)
                    _collect_peaks(r)
                    if r["ok"]:
                        all_ttfts.append(r["ttft_ms"])
                        all_p_tps.append(r["prompt_tps"])
                        all_g_tps.append(r["gen_tps"])
                    print(
                        f"  [{spec['id']} rep {rep}/{repetitions}] ok={r['ok']} TTFT={r['ttft_ms']}ms "
                        f"p_tps={r['prompt_tps']} g_tps={r['gen_tps']} gen_tok={r['generated_tokens']}",
                        flush=True,
                    )
                text_results[spec["id"]] = {
                    "category": spec["category"],
                    "median_ttft_ms": median_or_none([x["ttft_ms"] for x in runs]),
                    "median_prompt_tps": median_or_none([x["prompt_tps"] for x in runs]),
                    "median_gen_tps": median_or_none([x["gen_tps"] for x in runs]),
                    "runs": runs,
                }
            phase_out["text_prompts"] = text_results

            tool_results: dict[str, Any] = {}
            for tspec in TOOL_PROMPTS:
                runs = []
                evals = []
                for rep in range(1, repetitions + 1):
                    r = stream_chat_completion(
                        port=port,
                        server_pid=proc.pid,
                        messages=tspec["messages"],
                        max_tokens=tspec["max_tokens"],
                        tools=TOOL_SCHEMA,
                    )
                    ev = evaluate_tool_call_run(r, tspec["expect_tool"])
                    runs.append(r)
                    evals.append(ev)
                    _collect_peaks(r)
                    print(
                        f"  [{tspec['id']} rep {rep}/{repetitions}] ok={r['ok']} pass={ev['passed']} "
                        f"called={ev.get('tool_called')} TTFT={r['ttft_ms']}ms",
                        flush=True,
                    )
                tool_results[tspec["id"]] = {
                    "category": tspec["category"],
                    "expect_tool": tspec["expect_tool"],
                    "pass_count": sum(1 for e in evals if e["passed"]),
                    "total_reps": repetitions,
                    "median_ttft_ms": median_or_none([x["ttft_ms"] for x in runs]),
                    "median_prompt_tps": median_or_none([x["prompt_tps"] for x in runs]),
                    "median_gen_tps": median_or_none([x["gen_tps"] for x in runs]),
                    "evaluations": evals,
                    "runs": runs,
                }
            phase_out["tool_calling"] = tool_results

        if run_vision and mmproj_path is not None:
            vision_results: dict[str, Any] = {}
            for vspec in VISION_PROMPTS:
                img_p = Path(vspec["image_path"])
                data_url, img_res = encode_image_data_url(img_p)
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": vspec["question"]},
                        ],
                    }
                ]
                runs = []
                for rep in range(1, repetitions + 1):
                    r = stream_chat_completion(
                        port=port,
                        server_pid=proc.pid,
                        messages=msgs,
                        max_tokens=vspec["max_tokens"],
                    )
                    runs.append(r)
                    _collect_peaks(r)
                    if r["ok"]:
                        all_ttfts.append(r["ttft_ms"])
                        all_p_tps.append(r["prompt_tps"])
                        all_g_tps.append(r["gen_tps"])
                    print(
                        f"  [{vspec['id']} rep {rep}/{repetitions}] ok={r['ok']} TTFT={r['ttft_ms']}ms "
                        f"p_tps={r['prompt_tps']} g_tps={r['gen_tps']} res={img_res}",
                        flush=True,
                    )
                vision_results[vspec["id"]] = {
                    "category": vspec["category"],
                    "image_file": img_p.name,
                    "image_resolution": f"{img_res[0]}x{img_res[1]}",
                    "median_ttft_ms": median_or_none([x["ttft_ms"] for x in runs]),
                    "median_prompt_tps": median_or_none([x["prompt_tps"] for x in runs]),
                    "median_gen_tps": median_or_none([x["gen_tps"] for x in runs]),
                    "runs": runs,
                }
            phase_out["vision_prompts"] = vision_results

        phase_out["summary"] = {
            "status": "SUCCESS",
            "load_time_s": load_time_s,
            "median_ttft_ms": median_or_none(all_ttfts),
            "median_prompt_tps": median_or_none(all_p_tps),
            "median_gen_tps": median_or_none(all_g_tps),
            "peak_vram_used_mb": round(max(peak_vrams), 1) if peak_vrams else None,
            "peak_ram_used_mb": round(max(peak_rams), 1) if peak_rams else None,
            "min_ram_avail_mb": round(min(min_avail_rams), 1) if min_avail_rams else None,
            "peak_server_rss_mb": round(max(peak_rss), 1) if peak_rss else None,
        }
    except Exception as exc:
        phase_out["summary"] = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
        print(f"[{phase_name}] FAILED: {type(exc).__name__}: {exc}", flush=True)
    finally:
        stop_llama_server(proc, fh)
        time.sleep(1.0)
        phase_out["memory_after_unload"] = take_memory_snapshot()

    return phase_out


def main() -> None:
    parser = argparse.ArgumentParser(description="CASSANDRA Runtime Model Benchmark Runner")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mmproj-path", default=None)
    parser.add_argument("--mmproj-offload", choices=("true", "false"), default="true")
    parser.add_argument("--image-max-tokens", type=int, default=512)
    parser.add_argument("--binary", default=str(DEFAULT_LLAMA_BINARY))
    parser.add_argument("--port", type=int, default=12370)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--ubatch-size", type=int, default=256)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--reasoning-mode", default=None)
    parser.add_argument("--reasoning-format", default=None)
    parser.add_argument("--flash-attn", default="auto")
    parser.add_argument("--cache-ram-mib", type=int, default=512)
    parser.add_argument("--mode", choices=("text_only", "vision_only", "both_sequential"), default="both_sequential")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--extra-arg", action="append", default=[])
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    model_path = Path(args.model_path).resolve()
    mmproj_path = Path(args.mmproj_path).resolve() if args.mmproj_path else None
    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_json.parent / f"logs_{out_json.stem}"

    print(f"=== BENCHMARKING: {args.model_name} ===", flush=True)
    print(f"Computing SHA256 for {model_path.name}...", flush=True)
    model_sha256 = compute_sha256(model_path)
    mmproj_sha256 = compute_sha256(mmproj_path) if mmproj_path and mmproj_path.is_file() else None

    full_report: dict[str, Any] = {
        "benchmark_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "runtime_binary": str(binary),
        "runtime_version": probe_llama_version(binary),
        "artifacts": {
            "model_path": str(model_path),
            "model_size_bytes": model_path.stat().st_size,
            "model_size_mib": round(model_path.stat().st_size / (1024.0 * 1024.0), 2),
            "model_sha256": model_sha256,
            "mmproj_path": str(mmproj_path) if mmproj_path else None,
            "mmproj_size_bytes": mmproj_path.stat().st_size if mmproj_path and mmproj_path.is_file() else None,
            "mmproj_size_mib": round(mmproj_path.stat().st_size / (1024.0 * 1024.0), 2) if mmproj_path and mmproj_path.is_file() else None,
            "mmproj_sha256": mmproj_sha256,
        },
        "phases": {},
    }

    if args.mode in ("text_only", "both_sequential"):
        full_report["phases"]["text_only"] = run_benchmark_phase(
            phase_name="text_only",
            binary=binary,
            model_path=model_path,
            mmproj_path=None,
            mmproj_offload=False,
            image_max_tokens=0,
            port=args.port,
            ctx_size=args.ctx_size,
            batch_size=args.batch_size,
            ubatch_size=args.ubatch_size,
            n_gpu_layers=args.n_gpu_layers,
            repetitions=args.repetitions,
            reasoning_mode=args.reasoning_mode,
            reasoning_format=args.reasoning_format,
            flash_attn=args.flash_attn,
            cache_ram_mib=args.cache_ram_mib,
            extra_args=args.extra_arg,
            run_text=True,
            run_vision=False,
            log_dir=log_dir,
        )

    if args.mode in ("vision_only", "both_sequential") and mmproj_path is not None:
        full_report["phases"]["multimodal_vision"] = run_benchmark_phase(
            phase_name="multimodal_vision",
            binary=binary,
            model_path=model_path,
            mmproj_path=mmproj_path,
            mmproj_offload=(args.mmproj_offload == "true"),
            image_max_tokens=args.image_max_tokens,
            port=args.port + 1,
            ctx_size=args.ctx_size,
            batch_size=args.batch_size,
            ubatch_size=args.ubatch_size,
            n_gpu_layers=args.n_gpu_layers,
            repetitions=args.repetitions,
            reasoning_mode=args.reasoning_mode,
            reasoning_format=args.reasoning_format,
            flash_attn=args.flash_attn,
            cache_ram_mib=args.cache_ram_mib,
            extra_args=args.extra_arg,
            run_text=False,
            run_vision=True,
            log_dir=log_dir,
        )

    out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBENCHMARK JSON SAVED TO: {out_json}", flush=True)


if __name__ == "__main__":
    main()
