"""Local CPU-only embedding client powered by CASSANDRA's signed llama-server.exe (M6.1).

Design guarantees:
- 100% local, zero cloud embedding calls, zero PyTorch import overhead.
- Strictly CPU-only (`-ngl 0`) so 0 MiB of RTX 3050 VRAM is taken from the active Qwen LLM.
- Strictly localhost-bound (`127.0.0.1`) with bounded CPU threads so PySide6 stays responsive.
- Lazy loading: process starts only when embeddings are actually requested.
- RAM safety guard: refuses to spawn when free system RAM < `min_free_ram_mb`, enabling
  graceful fallback to FTS5 + Rust/PyO3 lexical retrieval.
- Idle auto-unload: terminates the worker automatically after `idle_unload_seconds` of
  inactivity (plus `atexit` cleanup) to protect 12 GB RAM headroom.
- Model-specific pooling & prompt formatting for Qwen3-Embedding-0.6B, EmbeddingGemma-300M,
  and BGE-M3, with finite-value validation, optional Matryoshka truncation, and unit L2 norm.
"""

from __future__ import annotations

import atexit
import http.client
import json
import logging
import math
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

import psutil

logger = logging.getLogger(__name__)

_DEFAULT_QWEN3_TASK = (
    "Given a user query in Indonesian or English, retrieve relevant personal memories "
    "or document passages that answer the query"
)


class EmbeddingError(RuntimeError):
    """Base error for local embedding operations."""


class EmbeddingMemoryGuardError(EmbeddingError):
    """Raised when available system RAM is below the safety floor for loading embeddings."""


class EmbeddingServerStartupError(EmbeddingError):
    """Raised when the local CPU llama-server embedding worker fails to start."""


@dataclass(frozen=True)
class EmbeddingModelProfile:
    """Tokenizer/instruction formatting and pooling rules for a local GGUF embedding model."""

    model_key: str
    pooling: str  # "last", "mean", "cls"
    native_dims: int
    supports_mrl: bool
    context_size: int = 2048
    query_prefix_style: str = "none"  # "qwen3_instruct", "embeddinggemma", "none"

    def format_query(self, query: str, *, task: str = _DEFAULT_QWEN3_TASK) -> str:
        clean = (query or "").strip()
        if not clean:
            return ""
        if self.query_prefix_style == "qwen3_instruct":
            return f"Instruct: {task}\nQuery:{clean}"
        if self.query_prefix_style == "embeddinggemma":
            return f"task: search result | query: {clean}"
        return clean

    def format_document(self, text: str, *, title: Optional[str] = None) -> str:
        clean = (text or "").strip()
        clean_title = (title or "").strip()
        if not clean:
            return ""
        if self.query_prefix_style == "embeddinggemma":
            return f"title: {clean_title or 'none'} | text: {clean}"
        if clean_title and clean_title.lower() not in clean[:120].lower():
            return f"{clean_title}\n{clean}"
        return clean


EMBEDDING_MODEL_PROFILES: dict[str, EmbeddingModelProfile] = {
    "qwen3-embedding-0.6b": EmbeddingModelProfile(
        model_key="qwen3-embedding-0.6b",
        pooling="last",
        native_dims=1024,
        supports_mrl=True,
        context_size=2048,
        query_prefix_style="qwen3_instruct",
    ),
    "embeddinggemma-300m": EmbeddingModelProfile(
        model_key="embeddinggemma-300m",
        pooling="mean",
        native_dims=768,
        supports_mrl=True,
        context_size=2048,
        query_prefix_style="embeddinggemma",
    ),
    "bge-m3": EmbeddingModelProfile(
        model_key="bge-m3",
        pooling="cls",
        native_dims=1024,
        supports_mrl=False,
        context_size=2048,
        query_prefix_style="none",
    ),
}


def resolve_embedding_profile(model_key: str) -> EmbeddingModelProfile:
    """Resolve an EmbeddingModelProfile by key or filename heuristic."""
    norm = (model_key or "").strip().lower()
    if norm in EMBEDDING_MODEL_PROFILES:
        return EMBEDDING_MODEL_PROFILES[norm]
    if "qwen3" in norm and "embed" in norm:
        return EMBEDDING_MODEL_PROFILES["qwen3-embedding-0.6b"]
    if "gemma" in norm:
        return EMBEDDING_MODEL_PROFILES["embeddinggemma-300m"]
    if "bge-m3" in norm or "bgem3" in norm:
        return EMBEDDING_MODEL_PROFILES["bge-m3"]
    return EmbeddingModelProfile(
        model_key=norm or "custom-gguf-embedding",
        pooling="mean",
        native_dims=768,
        supports_mrl=False,
        context_size=2048,
        query_prefix_style="none",
    )


def normalize_embedding_vector(
    vec: Sequence[float],
    *,
    target_dims: Optional[int] = None,
    allow_mrl: bool = False,
) -> list[float]:
    """Validate finite floats, apply optional MRL truncation, and L2-normalize to unit length."""
    if not vec:
        raise EmbeddingError("Embedding vector is empty.")
    values = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in values):
        raise EmbeddingError("Embedding vector contains NaN or Inf values.")
    if target_dims is not None and target_dims > 0 and target_dims < len(values):
        if not allow_mrl:
            raise EmbeddingError(
                f"Cannot truncate non-MRL embedding from {len(values)} to {target_dims} dimensions."
            )
        values = values[:target_dims]
    norm = math.sqrt(sum(x * x for x in values))
    if norm <= 1e-12:
        raise EmbeddingError("Embedding vector has zero L2 norm.")
    return [x / norm for x in values]


@dataclass(frozen=True)
class EmbeddingServerConfig:
    """Configuration for the local CPU-only llama-server embedding worker."""

    model_path: str
    model_key: str = "qwen3-embedding-0.6b"
    binary_path: str = "tools/llama.cpp/llama-server.exe"
    host: str = "127.0.0.1"
    port: int = 12346
    context_size: int = 2048
    batch_size: int = 2048
    ubatch_size: int = 2048
    threads: int = 6
    target_dims: Optional[int] = None  # Optional MRL truncation (e.g., 512)
    min_free_ram_mb: float = 1024.0
    idle_unload_seconds: float = 180.0
    startup_timeout_s: float = 45.0
    request_timeout_s: float = 30.0
    shutdown_timeout_s: float = 8.0
    pooling_override: Optional[str] = None

    def resolved_profile(self) -> EmbeddingModelProfile:
        prof = resolve_embedding_profile(self.model_key or Path(self.model_path).name)
        if self.pooling_override:
            return EmbeddingModelProfile(
                model_key=prof.model_key,
                pooling=self.pooling_override,
                native_dims=prof.native_dims,
                supports_mrl=prof.supports_mrl,
                context_size=self.context_size,
                query_prefix_style=prof.query_prefix_style,
            )
        return prof


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Abstract local embedding provider interface."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def is_loaded(self) -> bool: ...

    def embed_queries(
        self, queries: Sequence[str], *, task: str = _DEFAULT_QWEN3_TASK
    ) -> list[list[float]]: ...

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Optional[Sequence[Optional[str]]] = None,
    ) -> list[list[float]]: ...

    def unload(self) -> None: ...

    def diagnostics(self) -> dict[str, Any]: ...


def _default_ram_available_mb() -> float:
    return round(psutil.virtual_memory().available / (1024.0 * 1024.0), 2)


def _default_http_get(url: str, timeout_s: float) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return int(exc.code), body
    except Exception:
        return 0, ""


def _default_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex((host, int(port))) == 0


def _default_http_post_json(
    host: str,
    port: int,
    path: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, int(port), timeout=timeout_s)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return int(resp.status), data if isinstance(data, dict) else {"raw": data}
    finally:
        conn.close()


class LlamaCppEmbeddingClient:
    """Lazy-loading, CPU-only, auto-unloading local embedding worker using llama-server.exe."""

    def __init__(
        self,
        config: EmbeddingServerConfig,
        *,
        project_root: Optional[Path] = None,
        ram_available_mb_probe: Optional[Callable[[], float]] = None,
        popen_factory: Optional[Callable[[list[str]], Any]] = None,
        http_get: Optional[Callable[[str, float], tuple[int, str]]] = None,
        http_post_json: Optional[
            Callable[[str, int, str, dict[str, Any], float], tuple[int, dict[str, Any]]]
        ] = None,
        port_probe: Optional[Callable[[str, int], bool]] = None,
        validate_files: bool = True,
    ) -> None:
        self._config = config
        self._profile = config.resolved_profile()
        self._project_root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        self._ram_probe = ram_available_mb_probe or _default_ram_available_mb
        self._popen_factory = popen_factory
        self._http_get = http_get or _default_http_get
        self._http_post = http_post_json or _default_http_post_json
        self._port_probe = port_probe or _default_port_in_use
        self._validate_files = bool(validate_files)

        if config.host not in ("127.0.0.1", "localhost"):
            raise EmbeddingServerStartupError(
                f"Embedding server MUST bind strictly to localhost (127.0.0.1), got {config.host!r}."
            )

        self._lock = threading.RLock()
        self._process: Optional[Any] = None
        self._stderr_file: Optional[Any] = None
        self._stderr_path: Optional[Path] = None
        self._idle_timer: Optional[threading.Timer] = None
        self._loaded_at: Optional[float] = None
        self._last_used_at: Optional[float] = None
        self._load_count: int = 0
        self._unload_count: int = 0
        self._embed_calls: int = 0
        self._observed_dims: Optional[int] = None
        self._last_error: Optional[str] = None

        atexit.register(self._safe_atexit_unload)

    @property
    def config(self) -> EmbeddingServerConfig:
        return self._config

    @property
    def profile(self) -> EmbeddingModelProfile:
        return self._profile

    @property
    def model_id(self) -> str:
        dims_tag = f"-d{self.dimensions}" if self._config.target_dims else ""
        return f"{self._profile.model_key}{dims_tag}"

    @property
    def dimensions(self) -> int:
        if self._config.target_dims and self._profile.supports_mrl:
            return int(self._config.target_dims)
        if self._observed_dims is not None:
            return int(self._observed_dims)
        return int(self._profile.native_dims)

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (self._project_root / p).resolve()

    def build_command(self) -> list[str]:
        """Build the strictly CPU-only (`-ngl 0`) localhost llama-server command."""
        binary = self._resolve_path(self._config.binary_path)
        model = self._resolve_path(self._config.model_path)
        max_threads = max(1, min(int(self._config.threads), max(2, (os.cpu_count() or 4) // 2)))
        return [
            str(binary),
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(int(self._config.port)),
            "--device",
            "none",  # Prevent CUDA context initialization (true 0 MiB GPU VRAM!)
            "-ngl",
            "0",  # Strictly CPU-only: 0 MiB GPU VRAM!
            "--embeddings",
            "--pooling",
            self._profile.pooling,
            "--embd-normalize",
            "2",
            "-c",
            str(int(self._config.context_size)),
            "-b",
            str(int(self._config.batch_size)),
            "-ub",
            str(int(self._config.ubatch_size)),
            "-np",
            "1",
            "-t",
            str(max_threads),
            "--no-webui",
        ]

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            try:
                self._idle_timer.cancel()
            except Exception:
                pass
            self._idle_timer = None

    def _schedule_idle_unload_locked(self) -> None:
        self._cancel_idle_timer_locked()
        idle_s = float(self._config.idle_unload_seconds)
        if idle_s <= 0:
            return
        timer = threading.Timer(idle_s, self._on_idle_timeout)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _on_idle_timeout(self) -> None:
        with self._lock:
            if not self.is_loaded:
                return
            if (
                self._last_used_at is not None
                and (time.monotonic() - self._last_used_at) < float(self._config.idle_unload_seconds) * 0.9
            ):
                self._schedule_idle_unload_locked()
                return
            logger.info(
                "Auto-unloading idle local embedding worker '%s' to preserve RAM headroom.",
                self.model_id,
            )
            self.unload()

    def ensure_loaded(self) -> None:
        """Lazily start the CPU llama-server embedding worker after checking RAM headroom."""
        with self._lock:
            if self.is_loaded:
                self._last_used_at = time.monotonic()
                self._schedule_idle_unload_locked()
                return

            avail_mb = float(self._ram_probe())
            if avail_mb < float(self._config.min_free_ram_mb):
                self._last_error = (
                    f"ram_guard_blocked:{avail_mb:.0f}MiB<{self._config.min_free_ram_mb:.0f}MiB"
                )
                raise EmbeddingMemoryGuardError(
                    f"RAM bebas ({avail_mb:.0f} MiB) di bawah ambang aman embedding "
                    f"({self._config.min_free_ram_mb:.0f} MiB); beralih ke FTS5/Rust lexical."
                )

            if self._validate_files:
                bin_path = self._resolve_path(self._config.binary_path)
                mod_path = self._resolve_path(self._config.model_path)
                if not bin_path.is_file():
                    raise EmbeddingServerStartupError(f"llama-server.exe tidak ditemukan: {bin_path}")
                if not mod_path.is_file():
                    raise EmbeddingServerStartupError(f"Model embedding GGUF tidak ditemukan: {mod_path}")

            if self._port_probe("127.0.0.1", self._config.port):
                raise EmbeddingServerStartupError(
                    f"Port embedding 127.0.0.1:{self._config.port} sedang dipakai proses lain."
                )

            cmd = self.build_command()
            if self._popen_factory is not None:
                proc = self._popen_factory(cmd)
            else:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
                stderr_fh = tempfile.NamedTemporaryFile(
                    mode="w+",
                    encoding="utf-8",
                    errors="replace",
                    prefix="cassandra_emb_",
                    suffix=".log",
                    delete=False,
                )
                self._stderr_file = stderr_fh
                self._stderr_path = Path(stderr_fh.name)
                proc_env = os.environ.copy()
                proc_env["CUDA_VISIBLE_DEVICES"] = ""
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_fh,
                    env=proc_env,
                    creationflags=creationflags,
                )
            self._process = proc

            deadline = time.monotonic() + float(self._config.startup_timeout_s)
            health_url = f"http://127.0.0.1:{int(self._config.port)}/health"
            healthy = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    rc = proc.poll()
                    tail = self._read_stderr_tail()
                    self._process = None
                    self._cleanup_stderr_file()
                    self._last_error = f"process_exited_early:rc={rc}"
                    suffix = f" | stderr: {tail}" if tail else ""
                    raise EmbeddingServerStartupError(
                        f"Worker embedding llama-server berhenti dini (exit code {rc}){suffix}."
                    )
                status, _body = self._http_get(health_url, 1.0)
                if status == 200:
                    healthy = True
                    break
                time.sleep(0.15)

            if not healthy:
                self.unload()
                self._last_error = "health_timeout"
                raise EmbeddingServerStartupError(
                    f"Worker embedding gagal siap dalam {self._config.startup_timeout_s:.0f}s."
                )

            now = time.monotonic()
            self._loaded_at = now
            self._last_used_at = now
            self._load_count += 1
            self._last_error = None
            self._schedule_idle_unload_locked()
            logger.info(
                "Local CPU embedding worker started | model=%s pooling=%s port=%d ngl=0",
                self.model_id,
                self._profile.pooling,
                int(self._config.port),
            )

    def _read_stderr_tail(self, max_chars: int = 500) -> str:
        if self._stderr_path is None or not self._stderr_path.exists():
            return ""
        try:
            if self._stderr_file is not None:
                self._stderr_file.flush()
            text = self._stderr_path.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                return ""
            return text[-max_chars:].replace("\r\n", " | ").replace("\n", " | ")
        except Exception:
            return ""

    def _cleanup_stderr_file(self) -> None:
        fh = self._stderr_file
        path = self._stderr_path
        self._stderr_file = None
        self._stderr_path = None
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass

    def unload(self) -> None:
        """Stop the local embedding worker cleanly and release CPU RAM."""
        with self._lock:
            self._cancel_idle_timer_locked()
            proc = self._process
            self._process = None
            if proc is None:
                self._cleanup_stderr_file()
                return
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=float(self._config.shutdown_timeout_s))
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception as exc:
                logger.debug("Embedding worker cleanup warning: %s", exc)
            finally:
                self._cleanup_stderr_file()
            self._unload_count += 1

    def _safe_atexit_unload(self) -> None:
        try:
            self.unload()
        except Exception:
            pass

    def _slice_safe_batches(self, inputs: Sequence[str]) -> list[list[str]]:
        """Slice inputs into micro-batches that safely fit inside llama-server's -ub budget."""
        max_items = 8
        max_chars = max(1024, int(self._config.ubatch_size) * 2)
        batches: list[list[str]] = []
        current: list[str] = []
        current_chars = 0
        for item in inputs:
            item_len = len(item)
            if current and (len(current) >= max_items or current_chars + item_len > max_chars):
                batches.append(current)
                current = [item]
                current_chars = item_len
            else:
                current.append(item)
                current_chars += item_len
        if current:
            batches.append(current)
        return batches

    def _embed_raw_batch(self, inputs: Sequence[str]) -> list[list[float]]:
        if not inputs:
            return []
        self.ensure_loaded()
        vectors: list[list[float]] = []
        for sub_batch in self._slice_safe_batches(inputs):
            with self._lock:
                self._last_used_at = time.monotonic()
                self._schedule_idle_unload_locked()
                status, data = self._http_post(
                    "127.0.0.1",
                    int(self._config.port),
                    "/v1/embeddings",
                    {"input": list(sub_batch), "model": self.model_id},
                    float(self._config.request_timeout_s),
                )
                self._embed_calls += 1
                self._last_used_at = time.monotonic()

            if status != 200:
                raise EmbeddingError(
                    f"Local embedding endpoint error (HTTP {status}): {str(data)[:240]}"
                )
            rows = data.get("data")
            if not isinstance(rows, list) or len(rows) != len(sub_batch):
                raise EmbeddingError(
                    f"Unexpected /v1/embeddings response shape (expected {len(sub_batch)} vectors)."
                )
            # Preserve index ordering strictly
            rows_sorted = sorted(rows, key=lambda r: int(r.get("index", 0)))
            for row in rows_sorted:
                raw_vec = row.get("embedding")
                if not isinstance(raw_vec, list):
                    raise EmbeddingError("Missing 'embedding' list in /v1/embeddings payload.")
                norm_vec = normalize_embedding_vector(
                    raw_vec,
                    target_dims=self._config.target_dims,
                    allow_mrl=self._profile.supports_mrl,
                )
                self._observed_dims = len(norm_vec)
                vectors.append(norm_vec)
        return vectors

    def embed_queries(
        self,
        queries: Sequence[str],
        *,
        task: str = _DEFAULT_QWEN3_TASK,
    ) -> list[list[float]]:
        formatted = [self._profile.format_query(q, task=task) for q in queries]
        return self._embed_raw_batch(formatted)

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Optional[Sequence[Optional[str]]] = None,
    ) -> list[list[float]]:
        if titles is not None and len(titles) != len(texts):
            raise ValueError("titles length must match texts length.")
        formatted = [
            self._profile.format_document(
                txt, title=(titles[idx] if titles is not None else None)
            )
            for idx, txt in enumerate(texts)
        ]
        return self._embed_raw_batch(formatted)

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model_id": self.model_id,
                "model_key": self._profile.model_key,
                "pooling": self._profile.pooling,
                "query_prefix_style": self._profile.query_prefix_style,
                "dimensions": self.dimensions,
                "device": "cpu (ngl=0)",
                "port": int(self._config.port),
                "is_loaded": self.is_loaded,
                "load_count": self._load_count,
                "unload_count": self._unload_count,
                "embed_calls": self._embed_calls,
                "min_free_ram_mb": float(self._config.min_free_ram_mb),
                "idle_unload_seconds": float(self._config.idle_unload_seconds),
                "last_error": self._last_error,
            }
