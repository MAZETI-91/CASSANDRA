"""Managed lifecycle controller for CASSANDRA's local ``llama-server.exe`` process.

Security & reliability invariants:
- Strictly binds to ``127.0.0.1`` only (rejects ``0.0.0.0``, ``::``, or remote hosts).
- Starts ``llama-server`` lazily ONLY when a ``llama.cpp`` model is requested/active.
- Tracks and terminates ONLY the subprocess handle owned by CASSANDRA; never kills
  unrelated processes that may already occupy the configured port.
- Reuses an already-running, healthy CASSANDRA-owned server for the same model.
- Verifies both ``GET /health`` and ``GET /v1/models`` within a bounded timeout.
- Captures server diagnostics (including GPU offloaded layer counts) in a bounded
  in-memory ring buffer without ever logging user prompts or personal memories.
"""

from __future__ import annotations

import atexit
import collections
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from core.gguf_inspector import (
    GGUFInspectError,
    GGUFMetadata,
    compute_file_sha256,
    inspect_gguf_metadata,
)
from core.model_loader import ModelLoaderError, _measure_windows_ram_mb

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
_OFFLOAD_RE = re.compile(
    r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE
)
_CUDA_MODEL_BUF_RE = re.compile(
    r"CUDA0\s+model\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", re.IGNORECASE
)
_CPU_MAPPED_BUF_RE = re.compile(
    r"CPU_Mapped\s+model\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", re.IGNORECASE
)
_CUDA_HOST_MODEL_BUF_RE = re.compile(
    r"CUDA_Host\s+model\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", re.IGNORECASE
)
_GRAPH_SPLITS_RE = re.compile(
    r"graph:\s*nodes\s*=\s*\d+,\s*splits\s*=\s*(\d+)", re.IGNORECASE
)
_VRAM_OOM_PATTERNS: tuple[str, ...] = (
    "cuda error: out of memory",
    "failed to allocate",
    "cudamalloc failed",
    "out of memory",
    "not enough memory",
)


class LlamaServerConfigError(ModelLoaderError):
    """Raised when llama-server configuration violates safety or path checks."""


class LlamaServerStartupError(ModelLoaderError):
    """Raised when llama-server fails to start or pass health checks."""


class LlamaServerTimeoutError(LlamaServerStartupError):
    """Raised when llama-server does not become healthy within startup_timeout_s."""


def validate_loopback_host(host: str) -> str:
    """Enforce localhost-only binding (127.0.0.1); reject wildcard or remote binds."""
    cleaned = (host or "").strip().lower()
    if cleaned not in _ALLOWED_LOOPBACK_HOSTS:
        raise LlamaServerConfigError(
            f"Host llama-server tidak diizinkan ({host!r}). "
            "Hanya alamat loopback lokal '127.0.0.1' yang diizinkan."
        )
    return "127.0.0.1"


@dataclass(frozen=True)
class LlamaServerConfig:
    """Configuration for launching CASSANDRA's local llama-server subprocess."""

    binary_path: str = "tools/llama.cpp/llama-server.exe"
    model_path: str = "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf"
    model_alias: str = "qwen35-4b-q4-k-m"
    expected_architecture: Optional[str] = "qwen35"
    expected_sha256: Optional[str] = None
    host: str = "127.0.0.1"
    port: int = 12345
    n_gpu_layers: int = 99
    context_length: int = 4096
    batch_size: Optional[int] = None
    ubatch_size: Optional[int] = None
    parallel_slots: int = 1
    jinja: bool = True
    reasoning_mode: Optional[str] = "off"
    reasoning_format: Optional[str] = "deepseek"
    reasoning_budget: Optional[int] = None
    reasoning_budget_message: Optional[str] = None
    spec_type: Optional[str] = "none"
    cache_ram_mib: Optional[int] = 512
    flash_attn: Optional[str] = "auto"
    lazy_mode: Optional[str] = None
    load_mode: Optional[str] = None
    fit_mode: Optional[str] = None
    override_tensor: Optional[str] = None
    no_webui: bool = True
    no_mmproj: bool = True
    mmproj_path: Optional[str] = None
    mmproj_sha256: Optional[str] = None
    mmproj_offload: bool = True
    image_max_tokens: Optional[int] = 512
    image_min_tokens: Optional[int] = None
    strict_mmproj: bool = False
    log_verbosity: int = 4
    startup_timeout_s: float = 90.0
    shutdown_timeout_s: float = 10.0
    health_poll_interval_s: float = 0.25
    startup_min_free_ram_mb: float = 180.0
    extra_args: tuple[str, ...] = ()

    @classmethod
    def from_app_config(cls, config: Optional[dict[str, Any]] = None) -> "LlamaServerConfig":
        cfg = config or {}
        lc = cfg.get("llama_cpp", {}) if isinstance(cfg.get("llama_cpp"), dict) else {}
        return cls(
            binary_path=str(lc.get("binary_path", cls.binary_path)),
            model_path=str(lc.get("model_path", cls.model_path)),
            model_alias=str(lc.get("model_alias", cls.model_alias)),
            expected_architecture=lc.get("expected_architecture", cls.expected_architecture),
            expected_sha256=lc.get("expected_sha256"),
            host=str(lc.get("host", cls.host)),
            port=int(lc.get("port", cls.port)),
            n_gpu_layers=int(lc.get("n_gpu_layers", cls.n_gpu_layers)),
            context_length=int(lc.get("context_length", cls.context_length)),
            batch_size=(
                int(lc["batch_size"]) if lc.get("batch_size") is not None else cls.batch_size
            ),
            ubatch_size=(
                int(lc["ubatch_size"]) if lc.get("ubatch_size") is not None else cls.ubatch_size
            ),
            parallel_slots=max(1, int(lc.get("parallel_slots", cls.parallel_slots))),
            jinja=bool(lc.get("jinja", cls.jinja)),
            reasoning_mode=lc.get("reasoning_mode", cls.reasoning_mode),
            reasoning_format=lc.get("reasoning_format", cls.reasoning_format),
            reasoning_budget=(
                int(lc["reasoning_budget"])
                if lc.get("reasoning_budget") is not None
                else cls.reasoning_budget
            ),
            reasoning_budget_message=lc.get("reasoning_budget_message", cls.reasoning_budget_message),
            spec_type=lc.get("spec_type", cls.spec_type),
            cache_ram_mib=(
                int(lc["cache_ram_mib"])
                if lc.get("cache_ram_mib") is not None
                else cls.cache_ram_mib
            ),
            flash_attn=lc.get("flash_attn", cls.flash_attn),
            lazy_mode=lc.get("lazy_mode", cls.lazy_mode),
            no_webui=bool(lc.get("no_webui", cls.no_webui)),
            no_mmproj=bool(lc.get("no_mmproj", cls.no_mmproj)),
            mmproj_path=(
                str(lc["mmproj_path"]).strip()
                if lc.get("mmproj_path") is not None and str(lc["mmproj_path"]).strip()
                else cls.mmproj_path
            ),
            mmproj_sha256=(
                str(lc["mmproj_sha256"]).strip()
                if lc.get("mmproj_sha256") is not None and str(lc["mmproj_sha256"]).strip()
                else cls.mmproj_sha256
            ),
            mmproj_offload=bool(lc.get("mmproj_offload", cls.mmproj_offload)),
            image_max_tokens=(
                int(lc["image_max_tokens"])
                if lc.get("image_max_tokens") is not None
                else cls.image_max_tokens
            ),
            image_min_tokens=(
                int(lc["image_min_tokens"])
                if lc.get("image_min_tokens") is not None
                else cls.image_min_tokens
            ),
            strict_mmproj=bool(lc.get("strict_mmproj", cls.strict_mmproj)),
            log_verbosity=int(lc.get("log_verbosity", cls.log_verbosity)),
            startup_timeout_s=float(lc.get("startup_timeout_s", cls.startup_timeout_s)),
            shutdown_timeout_s=float(lc.get("shutdown_timeout_s", cls.shutdown_timeout_s)),
            health_poll_interval_s=float(
                lc.get("health_poll_interval_s", cls.health_poll_interval_s)
            ),
            startup_min_free_ram_mb=float(
                lc.get("startup_min_free_ram_mb", cls.startup_min_free_ram_mb)
            ),
            extra_args=tuple(str(x) for x in (lc.get("extra_args") or ())),
        )


def _default_http_get(url: str, timeout_s: float) -> tuple[int, str]:
    """Direct localhost HTTP GET bypassing any system HTTP proxy variables."""
    import http.client
    from urllib.parse import urlparse

    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn = http.client.HTTPConnection(host, port, timeout=max(0.5, float(timeout_s)))
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return int(resp.status), body
    except (http.client.HTTPException, TimeoutError, OSError):
        return 0, ""
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _default_is_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _cleanup_weak_manager(ref: "weakref.ref[LlamaServerManager]") -> None:
    mgr = ref()
    if mgr is not None:
        try:
            mgr.stop()
        except Exception:
            pass


class LlamaServerManager:
    """Starts, health-checks, and gracefully stops CASSANDRA's owned llama-server."""

    def __init__(
        self,
        config: Optional[LlamaServerConfig] = None,
        *,
        project_root: Optional[Path] = None,
        popen_factory: Optional[Callable[..., Any]] = None,
        http_get: Optional[Callable[[str, float], tuple[int, str]]] = None,
        port_probe: Optional[Callable[[str, int], bool]] = None,
        version_probe: Optional[Callable[[Path], Optional[str]]] = None,
        gguf_inspector: Optional[Callable[..., GGUFMetadata]] = None,
        verify_gguf_header: bool = True,
    ) -> None:
        self._config = config or LlamaServerConfig()
        # Validate loopback immediately at construction time
        self._host = validate_loopback_host(self._config.host)
        if not (1 <= int(self._config.port) <= 65535):
            raise LlamaServerConfigError(f"Port llama-server tidak valid: {self._config.port}")
        self._port = int(self._config.port)
        self._project_root = project_root or PROJECT_ROOT

        self._popen_factory = popen_factory
        self._http_get = http_get or _default_http_get
        self._port_probe = port_probe or _default_is_port_open
        self._version_probe = version_probe
        self._gguf_inspector = gguf_inspector or inspect_gguf_metadata
        self._verify_gguf_header = bool(verify_gguf_header)

        self._lock = threading.RLock()
        self._log_lock = threading.Lock()
        self._process: Any = None
        self._active_model_path: Optional[Path] = None
        self._active_model_alias: Optional[str] = None
        self._active_mmproj_path: Optional[Path] = None
        self._vision_enabled: bool = False
        self._active_launch_args: tuple[str, ...] = ()
        self._runtime_version: Optional[str] = None
        self._last_error: Optional[str] = None
        self._offloaded_layers: Optional[int] = None
        self._total_layers: Optional[int] = None
        self._cuda_model_buffer_mb: float = 0.0
        self._cpu_mapped_buffer_mb: float = 0.0
        self._cuda_host_model_buffer_mb: float = 0.0
        self._graph_splits: Optional[int] = None
        self._last_gguf_metadata: Optional[GGUFMetadata] = None
        self._log_lines: collections.deque[str] = collections.deque(maxlen=400)
        self._reader_thread: Optional[threading.Thread] = None
        self._started_at: Optional[float] = None
        self._last_startup_ms: Optional[float] = None
        self._sha256_cache: dict[tuple[str, int, int], str] = {}

        atexit.register(_cleanup_weak_manager, weakref.ref(self))

    @property
    def config(self) -> LlamaServerConfig:
        return self._config

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self._port}"

    @property
    def api_base_url(self) -> str:
        return f"http://{self._host}:{self._port}/v1"

    @property
    def is_process_alive(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> Optional[int]:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return getattr(self._process, "pid", None)
            return None

    @property
    def runtime_version(self) -> Optional[str]:
        if self._runtime_version is None:
            self._runtime_version = self.probe_version()
        return self._runtime_version

    @property
    def offloaded_layers(self) -> Optional[int]:
        return self._offloaded_layers

    @property
    def total_layers(self) -> Optional[int]:
        return self._total_layers

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def last_launch_args(self) -> tuple[str, ...]:
        return self._active_launch_args

    @property
    def last_startup_ms(self) -> Optional[float]:
        return self._last_startup_ms

    @property
    def last_gguf_metadata(self) -> Optional[GGUFMetadata]:
        return self._last_gguf_metadata

    @property
    def vision_enabled(self) -> bool:
        return self._vision_enabled and self.is_process_alive

    @property
    def active_mmproj_path(self) -> Optional[Path]:
        return self._active_mmproj_path

    def recent_log_lines(self, limit: int = 40) -> list[str]:
        with self._log_lock:
            return list(self._log_lines)[-max(1, int(limit)) :]

    def resolve_path(self, raw_path: str | Path) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (self._project_root / p)

    def update_config(self, new_config: LlamaServerConfig) -> None:
        """Update server config (validating loopback host) without starting it."""
        new_host = validate_loopback_host(new_config.host)
        if not (1 <= int(new_config.port) <= 65535):
            raise LlamaServerConfigError(f"Port llama-server tidak valid: {new_config.port}")
        with self._lock:
            self._config = new_config
            self._host = new_host
            self._port = int(new_config.port)

    def probe_version(self) -> Optional[str]:
        """Run ``llama-server --version`` once to capture exact runtime build/commit."""
        binary = self.resolve_path(self._config.binary_path)
        if self._version_probe is not None:
            try:
                ver = self._version_probe(binary)
                if ver:
                    self._runtime_version = ver.strip()
                return self._runtime_version
            except Exception:
                return None

        if not binary.is_file():
            return None

        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        )
        try:
            completed = subprocess.run(
                [str(binary), "--version"],
                capture_output=True,
                text=True,
                timeout=10.0,
                creationflags=creationflags,
                check=False,
            )
            combined = (completed.stdout or "") + "\n" + (completed.stderr or "")
            for line in combined.splitlines():
                stripped = line.strip()
                if stripped.lower().startswith("version:"):
                    self._runtime_version = stripped.split(":", 1)[1].strip()
                    return self._runtime_version
            first_non_empty = next((ln.strip() for ln in combined.splitlines() if ln.strip()), None)
            if first_non_empty:
                self._runtime_version = first_non_empty[:120]
            return self._runtime_version
        except Exception as exc:
            logger.debug("Could not query llama-server --version: %s", exc)
            return None

    def build_launch_args(
        self,
        *,
        model_path: Optional[str | Path] = None,
        model_alias: Optional[str] = None,
        context_length: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        mmproj_path: Optional[str | Path] = None,
        no_mmproj: Optional[bool] = None,
        mmproj_offload: Optional[bool] = None,
    ) -> list[str]:
        """Construct the exact validated CLI arguments for llama-server."""
        host = validate_loopback_host(self._config.host)
        binary = self.resolve_path(self._config.binary_path)
        resolved_model = self.resolve_path(model_path or self._config.model_path)
        ctx = int(context_length if context_length is not None else self._config.context_length)
        ngl = int(n_gpu_layers if n_gpu_layers is not None else self._config.n_gpu_layers)
        alias = (model_alias or self._config.model_alias or "").strip()
        disable_mmproj = self._config.no_mmproj if no_mmproj is None else bool(no_mmproj)
        raw_mmproj = mmproj_path if mmproj_path is not None else self._config.mmproj_path
        use_mmproj_offload = (
            self._config.mmproj_offload
            if mmproj_offload is None
            else bool(mmproj_offload)
        )

        args = [
            str(binary),
            "-m",
            str(resolved_model),
            "--host",
            host,
            "--port",
            str(self._port),
            "-ngl",
            str(ngl),
            "-c",
            str(max(512, ctx)),
            "-np",
            str(max(1, int(self._config.parallel_slots))),
        ]
        if self._config.batch_size is not None and int(self._config.batch_size) > 0:
            args.extend(["-b", str(int(self._config.batch_size))])
        if self._config.ubatch_size is not None and int(self._config.ubatch_size) > 0:
            args.extend(["-ub", str(int(self._config.ubatch_size))])
        if self._config.jinja:
            args.append("--jinja")
        if alias:
            args.extend(["-a", alias])
        if self._config.reasoning_mode:
            args.extend(["--reasoning", str(self._config.reasoning_mode)])
        if self._config.reasoning_format:
            args.extend(["--reasoning-format", str(self._config.reasoning_format)])
        if self._config.reasoning_budget is not None:
            args.extend(["--reasoning-budget", str(int(self._config.reasoning_budget))])
        if self._config.reasoning_budget_message:
            args.extend(["--reasoning-budget-message", str(self._config.reasoning_budget_message)])
        if self._config.spec_type:
            args.extend(["--spec-type", str(self._config.spec_type)])
        if self._config.cache_ram_mib is not None and int(self._config.cache_ram_mib) >= 0:
            args.extend(["-cram", str(int(self._config.cache_ram_mib))])
        if self._config.flash_attn:
            args.extend(["-fa", str(self._config.flash_attn)])
        if self._config.lazy_mode:
            args.extend(["--lazy-mode", str(self._config.lazy_mode)])
        if self._config.load_mode:
            args.extend(["--load-mode", str(self._config.load_mode)])
        if self._config.fit_mode:
            args.extend(["-fit", str(self._config.fit_mode)])
        if self._config.override_tensor:
            args.extend(["-ot", str(self._config.override_tensor)])
        if self._config.no_webui:
            args.append("--no-webui")
        if not disable_mmproj and raw_mmproj:
            resolved_mmproj = self.resolve_path(raw_mmproj)
            args.extend(["-mm", str(resolved_mmproj)])
            args.append("--mmproj-offload" if use_mmproj_offload else "--no-mmproj-offload")
            if self._config.image_min_tokens is not None and int(self._config.image_min_tokens) > 0:
                args.extend(["--image-min-tokens", str(int(self._config.image_min_tokens))])
            if self._config.image_max_tokens is not None and int(self._config.image_max_tokens) > 0:
                args.extend(["--image-max-tokens", str(int(self._config.image_max_tokens))])
        elif disable_mmproj:
            args.append("--no-mmproj")
        args.extend(["--log-verbosity", str(int(self._config.log_verbosity))])
        if self._config.extra_args:
            args.extend(self._config.extra_args)
        return args

    def check_health(self, timeout_s: float = 2.0) -> tuple[bool, str]:
        """Query GET /health and GET /v1/models on the local loopback server."""
        code, body = self._http_get(f"{self.base_url}/health", timeout_s)
        if code != 200:
            if code == 503:
                return False, "loading"
            return False, f"health_http_{code}"

        # Accept {"status": "ok"} or plain "ok"
        if body.strip():
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    status_val = str(parsed.get("status", "ok")).strip().lower()
                    if status_val not in ("ok", "ready"):
                        return False, f"health_status_{status_val}"
            except json.JSONDecodeError:
                pass

        m_code, m_body = self._http_get(f"{self.api_base_url}/models", timeout_s)
        if m_code != 200:
            return False, f"models_http_{m_code}"
        try:
            m_json = json.loads(m_body) if m_body.strip() else {}
            data = m_json.get("data") if isinstance(m_json, dict) else None
            models = m_json.get("models") if isinstance(m_json, dict) else None
            if (isinstance(data, list) and len(data) > 0) or (
                isinstance(models, list) and len(models) > 0
            ):
                return True, "ok"
            return False, "models_empty"
        except json.JSONDecodeError:
            return False, "models_invalid_json"

    def is_healthy(self, timeout_s: float = 1.5) -> bool:
        """Return True ONLY when CASSANDRA's owned process is alive AND healthy."""
        if not self.is_process_alive:
            return False
        ok, _ = self.check_health(timeout_s=timeout_s)
        return ok

    def _drain_output(self, stream: Any) -> None:
        """Read server stdout/stderr in a daemon thread to avoid pipe deadlocks."""
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, b""):
                if not raw_line:
                    break
                text = (
                    raw_line.decode("utf-8", errors="replace").rstrip()
                    if isinstance(raw_line, (bytes, bytearray))
                    else str(raw_line).rstrip()
                )
                if not text:
                    continue
                with self._log_lock:
                    self._log_lines.append(text)
                    m = _OFFLOAD_RE.search(text)
                    if m:
                        self._offloaded_layers = int(m.group(1))
                        self._total_layers = int(m.group(2))
                    m_cuda = _CUDA_MODEL_BUF_RE.search(text)
                    if m_cuda:
                        self._cuda_model_buffer_mb = round(float(m_cuda.group(1)), 2)
                    m_cpu = _CPU_MAPPED_BUF_RE.search(text)
                    if m_cpu:
                        self._cpu_mapped_buffer_mb = round(
                            self._cpu_mapped_buffer_mb + float(m_cpu.group(1)), 2
                        )
                    m_host = _CUDA_HOST_MODEL_BUF_RE.search(text)
                    if m_host:
                        self._cuda_host_model_buffer_mb = round(
                            self._cuda_host_model_buffer_mb + float(m_host.group(1)), 2
                        )
                    m_sp = _GRAPH_SPLITS_RE.search(text)
                    if m_sp:
                        self._graph_splits = int(m_sp.group(1))
        except Exception:
            pass

    def _detected_vram_oom_in_logs(self) -> bool:
        joined = "\n".join(self.recent_log_lines(60)).lower()
        return any(pat in joined for pat in _VRAM_OOM_PATTERNS)

    def _get_cached_sha256(self, file_path: Path) -> str:
        st = file_path.stat()
        key = (str(file_path.resolve()), int(st.st_size), int(st.st_mtime_ns))
        cached = self._sha256_cache.get(key)
        if cached is not None:
            return cached
        digest = compute_file_sha256(file_path)
        self._sha256_cache[key] = digest
        return digest

    def start(
        self,
        *,
        model_path: Optional[str | Path] = None,
        model_alias: Optional[str] = None,
        context_length: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        expected_architecture: Optional[str] = None,
        expected_sha256: Optional[str] = None,
        mmproj_path: Optional[str | Path] = None,
        no_mmproj: Optional[bool] = None,
        mmproj_offload: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Start the local llama-server (or reuse healthy owned instance for identical profile)."""
        with self._lock:
            resolved_model = self.resolve_path(model_path or self._config.model_path)
            resolved_binary = self.resolve_path(self._config.binary_path)
            want_arch = (
                expected_architecture
                if expected_architecture is not None
                else self._config.expected_architecture
            )
            want_sha = (
                expected_sha256
                if expected_sha256 is not None
                else self._config.expected_sha256
            )
            effective_alias = (model_alias or self._config.model_alias or "qwen35-4b-q4-k-m").strip()
            disable_mmproj_pre = self._config.no_mmproj if no_mmproj is None else bool(no_mmproj)
            raw_mmproj_pre = mmproj_path if mmproj_path is not None else self._config.mmproj_path
            resolved_mmproj_pre = (
                self.resolve_path(raw_mmproj_pre)
                if (not disable_mmproj_pre and raw_mmproj_pre)
                else None
            )
            planned_args_pre = tuple(
                self.build_launch_args(
                    model_path=resolved_model,
                    model_alias=effective_alias,
                    context_length=context_length,
                    n_gpu_layers=n_gpu_layers,
                    mmproj_path=resolved_mmproj_pre,
                    no_mmproj=disable_mmproj_pre,
                    mmproj_offload=mmproj_offload,
                )
            )

            # Reuse running CASSANDRA-owned server ONLY when model, alias, vision mode, and flags match
            if (
                self._process is not None
                and self._process.poll() is None
                and self._active_model_path is not None
                and self._active_model_path.resolve() == resolved_model.resolve()
                and self._active_model_alias == effective_alias
                and self._active_launch_args == planned_args_pre
            ):
                ok, reason = self.check_health(timeout_s=2.0)
                if ok:
                    logger.info(
                        "Reusing healthy CASSANDRA llama-server (pid=%s, port=%d, alias=%s).",
                        getattr(self._process, "pid", None),
                        self._port,
                        effective_alias,
                    )
                    return self.status_summary()
                logger.warning(
                    "Owned llama-server is unhealthy (%s); restarting cleanly.", reason
                )
                self.stop()
            elif self._process is not None:
                # Owned server is dead or serving a different model/profile -> stop cleanly first
                self.stop()

            # Verify binary & model paths exist (unless mocked popen_factory is injected for unit tests)
            if self._popen_factory is None:
                if not resolved_binary.is_file():
                    msg = f"Binary llama-server tidak ditemukan di '{resolved_binary}'."
                    self._last_error = msg
                    raise LlamaServerStartupError(msg)
                if not resolved_model.is_file():
                    msg = f"File model GGUF tidak ditemukan di '{resolved_model}'."
                    self._last_error = msg
                    raise LlamaServerStartupError(msg)

            # Verify GGUF metadata/architecture (and cached SHA-256 when expected_sha256 is set)
            if self._verify_gguf_header and resolved_model.is_file():
                try:
                    use_custom_inspector = self._gguf_inspector is not inspect_gguf_metadata
                    meta = self._gguf_inspector(
                        resolved_model,
                        compute_sha256=bool(want_sha) if use_custom_inspector else False,
                    )
                    self._last_gguf_metadata = meta
                except GGUFInspectError as exc:
                    msg = f"Metadata GGUF tidak valid untuk '{resolved_model.name}': {exc}"
                    self._last_error = msg
                    raise LlamaServerStartupError(msg) from exc

                if want_arch and (meta.architecture or "").lower() != want_arch.lower():
                    msg = (
                        f"Arsitektur GGUF tidak cocok: ditemukan '{meta.architecture}', "
                        f"diharapkan '{want_arch}'."
                    )
                    self._last_error = msg
                    raise LlamaServerStartupError(msg)
                if want_sha:
                    actual_sha = (
                        meta.sha256
                        if meta.sha256
                        else self._get_cached_sha256(resolved_model)
                    )
                    if actual_sha.lower() != want_sha.lower():
                        msg = (
                            f"SHA-256 file GGUF tidak cocok untuk '{resolved_model.name}'."
                        )
                        self._last_error = msg
                        raise LlamaServerStartupError(msg)

            # Never kill an external process already using the configured port
            if self._port_probe(self._host, self._port):
                msg = (
                    f"Port {self._host}:{self._port} sudah digunakan proses lain di luar "
                    "CASSANDRA. Ubah port pada konfigurasi llama_cpp; CASSANDRA tidak "
                    "akan mematikan proses eksternal."
                )
                self._last_error = msg
                raise LlamaServerStartupError(msg)

            # Capture version before starting
            if self._runtime_version is None:
                self.probe_version()

            # Resolve optional multimodal vision projector (mmproj) cleanly
            disable_mmproj = disable_mmproj_pre
            raw_mmproj = raw_mmproj_pre
            resolved_mmproj: Optional[Path] = None
            if not disable_mmproj and raw_mmproj:
                cand_mmproj = self.resolve_path(raw_mmproj)
                if self._popen_factory is not None or cand_mmproj.is_file():
                    resolved_mmproj = cand_mmproj
                    if (
                        self._verify_gguf_header
                        and cand_mmproj.is_file()
                        and self._config.mmproj_sha256
                    ):
                        try:
                            actual_mm_sha = self._get_cached_sha256(cand_mmproj)
                            if actual_mm_sha.lower() != self._config.mmproj_sha256.lower():
                                if self._config.strict_mmproj:
                                    msg = (
                                        f"SHA-256 projector multimodal '{cand_mmproj.name}' tidak cocok "
                                        "dengan checksum terverifikasi profil Vision."
                                    )
                                    self._last_error = msg
                                    raise LlamaServerStartupError(msg)
                                logger.warning(
                                    "mmproj SHA-256 mismatch for '%s'; falling back to text-only (--no-mmproj).",
                                    cand_mmproj.name,
                                )
                                resolved_mmproj = None
                                disable_mmproj = True
                        except LlamaServerStartupError:
                            raise
                        except Exception as exc:
                            logger.warning("Could not verify mmproj SHA-256 (%s); continuing.", exc)
                else:
                    if self._config.strict_mmproj:
                        msg = (
                            f"File multimodal projector tidak ditemukan di '{cand_mmproj}'. "
                            "Profil Vision memerlukan file mmproj yang valid."
                        )
                        self._last_error = msg
                        raise LlamaServerStartupError(msg)
                    logger.warning(
                        "Configured mmproj not found at '%s'; starting text-only (--no-mmproj).",
                        cand_mmproj,
                    )
                    disable_mmproj = True

            launch_args = self.build_launch_args(
                model_path=resolved_model,
                model_alias=effective_alias,
                context_length=context_length,
                n_gpu_layers=n_gpu_layers,
                mmproj_path=resolved_mmproj,
                no_mmproj=disable_mmproj,
                mmproj_offload=mmproj_offload,
            )
            with self._log_lock:
                self._log_lines.clear()
                self._offloaded_layers = None
                self._cuda_model_buffer_mb = 0.0
                self._cpu_mapped_buffer_mb = 0.0
                self._cuda_host_model_buffer_mb = 0.0
                self._graph_splits = None
            self._total_layers = (
                self._last_gguf_metadata.block_count
                if self._last_gguf_metadata is not None
                else None
            )
            self._last_error = None

            logger.info(
                "Starting CASSANDRA llama-server on %s:%d (ctx=%s, ngl=%s, slots=%d)",
                self._host,
                self._port,
                context_length or self._config.context_length,
                n_gpu_layers if n_gpu_layers is not None else self._config.n_gpu_layers,
                self._config.parallel_slots,
            )

            t0 = time.perf_counter()
            effective_alias = (model_alias or self._config.model_alias or "qwen35-4b-q4-k-m").strip()

            try:
                if self._popen_factory is not None:
                    proc = self._popen_factory(launch_args)
                else:
                    creationflags = (
                        getattr(subprocess, "CREATE_NO_WINDOW", 0)
                        if os.name == "nt"
                        else 0
                    )
                    proc = subprocess.Popen(
                        launch_args,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        cwd=str(resolved_binary.parent),
                        creationflags=creationflags,
                    )
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                if winerr == 4551 or "application control" in str(exc).lower():
                    msg = (
                        "Windows Application Control / Smart App Control memblokir "
                        f"eksekusi '{resolved_binary.name}' karena binary tidak ditandatangani "
                        f"secara digital (WinError {winerr or 4551}). "
                        "Gunakan runtime bertanda tangan resmi."
                    )
                else:
                    msg = f"Gagal menjalankan llama-server: {exc}"
                self._last_error = msg
                raise LlamaServerStartupError(msg) from exc

            self._process = proc
            self._active_model_path = resolved_model
            self._active_model_alias = effective_alias
            self._active_mmproj_path = resolved_mmproj if not disable_mmproj else None
            self._vision_enabled = bool(resolved_mmproj is not None and not disable_mmproj)
            self._active_launch_args = tuple(launch_args)
            self._started_at = time.monotonic()

            if getattr(proc, "stdout", None) is not None:
                self._reader_thread = threading.Thread(
                    target=self._drain_output,
                    args=(proc.stdout,),
                    name="CassandraLlamaServerLogReader",
                    daemon=True,
                )
                self._reader_thread.start()

            # Wait for server readiness within startup_timeout_s
            deadline = time.monotonic() + max(0.2, float(self._config.startup_timeout_s))
            poll_interval = max(0.02, float(self._config.health_poll_interval_s))
            last_reason = "starting"

            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    # Wait briefly for reader thread to flush last stderr lines
                    if self._reader_thread is not None:
                        self._reader_thread.join(timeout=0.5)
                    oom_hint = " (kemungkinan VRAM tidak mencukupi)" if self._detected_vram_oom_in_logs() else ""
                    tail = " | ".join(self.recent_log_lines(4))
                    self.stop()
                    msg = (
                        f"llama-server berhenti sebelum siap (exit code {rc}){oom_hint}."
                        + (f" Detail: {tail[:240]}" if tail else "")
                    )
                    self._last_error = msg
                    raise LlamaServerStartupError(msg)

                # Live host RAM safety floor during real subprocess loading (prevents Windows freeze/OOM)
                if self._popen_factory is None and self._config.startup_min_free_ram_mb > 0:
                    _, ram_avail_now, _ = _measure_windows_ram_mb()
                    if (
                        ram_avail_now is not None
                        and ram_avail_now < float(self._config.startup_min_free_ram_mb)
                    ):
                        self.stop()
                        msg = (
                            f"Pemuatan '{effective_alias}' dibatalkan otomatis demi keamanan: "
                            f"RAM bebas turun ke {ram_avail_now:.0f} MiB "
                            f"(< batas aman {self._config.startup_min_free_ram_mb:.0f} MiB)."
                        )
                        self._last_error = msg
                        raise LlamaServerStartupError(msg)

                ok, reason = self.check_health(timeout_s=min(2.0, max(0.2, deadline - time.monotonic())))
                if ok:
                    self._last_startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    logger.info(
                        "CASSANDRA llama-server ready in %.1f ms | pid=%s offloaded=%s/%s",
                        self._last_startup_ms,
                        getattr(proc, "pid", None),
                        self._offloaded_layers,
                        self._total_layers,
                    )
                    return self.status_summary()

                last_reason = reason
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(poll_interval, remaining))

            # Startup timed out -> stop ONLY our owned process cleanly
            self.stop()
            msg = (
                f"Timeout menunggu llama-server siap setelah "
                f"{self._config.startup_timeout_s:.1f} dtk (status terakhir: {last_reason})."
            )
            self._last_error = msg
            raise LlamaServerTimeoutError(msg)

    def stop(self) -> bool:
        """Gracefully terminate ONLY the CASSANDRA-owned llama-server process."""
        with self._lock:
            proc = self._process
            self._process = None
            self._active_model_path = None
            self._active_model_alias = None
            self._active_mmproj_path = None
            self._vision_enabled = False
            self._started_at = None
            if proc is None:
                return True

            was_running = proc.poll() is None
            if was_running:
                try:
                    proc.terminate()
                except Exception as exc:
                    logger.debug("Error calling terminate() on llama-server: %s", exc)
                try:
                    proc.wait(timeout=max(0.5, float(self._config.shutdown_timeout_s)))
                except Exception:
                    logger.warning(
                        "llama-server (pid=%s) did not exit gracefully within %.1fs; killing owned handle.",
                        getattr(proc, "pid", None),
                        self._config.shutdown_timeout_s,
                    )
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass

            for stream_name in ("stdout", "stderr", "stdin"):
                stream = getattr(proc, stream_name, None)
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

            if self._reader_thread is not None and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=1.0)
            self._reader_thread = None

            if was_running:
                logger.info(
                    "Stopped CASSANDRA llama-server (pid=%s).",
                    getattr(proc, "pid", None),
                )
                # Wait briefly for loopback port to release cleanly before another profile starts
                if self._popen_factory is None:
                    port_deadline = time.monotonic() + 3.0
                    while time.monotonic() < port_deadline and self._port_probe(self._host, self._port):
                        time.sleep(0.1)
            return True

    def status_summary(self) -> dict[str, Any]:
        """Return observable, metadata-only server lifecycle status."""
        alive = self.is_process_alive
        return {
            "running": alive,
            "pid": self.pid,
            "host": self._host,
            "port": self._port,
            "endpoint": self.api_base_url,
            "model_path": str(self._active_model_path) if self._active_model_path else None,
            "vision_enabled": bool(self._vision_enabled and alive),
            "mmproj_path": str(self._active_mmproj_path) if self._active_mmproj_path else None,
            "mmproj_offload": bool(self._config.mmproj_offload),
            "runtime_version": self._runtime_version,
            "offloaded_layers": self._offloaded_layers,
            "total_layers": self._total_layers,
            "cuda_model_buffer_mb": self._cuda_model_buffer_mb,
            "cpu_mapped_buffer_mb": self._cpu_mapped_buffer_mb,
            "cuda_host_model_buffer_mb": self._cuda_host_model_buffer_mb,
            "graph_splits": self._graph_splits,
            "full_vram_resident": bool(
                alive
                and self._cuda_model_buffer_mb > 0.0
                and self._cpu_mapped_buffer_mb == 0.0
                and self._cuda_host_model_buffer_mb == 0.0
            ),
            "last_startup_ms": self._last_startup_ms,
            "last_error": self._last_error,
            "launch_args": list(self._active_launch_args),
        }
