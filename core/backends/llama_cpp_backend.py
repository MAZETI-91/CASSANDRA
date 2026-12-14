"""Local OpenAI-compatible HTTP backend for ``llama.cpp`` ``llama-server.exe``.

Uses ONLY Python's standard library (``urllib.request`` / ``http.client`` / ``json``)
so CASSANDRA's existing ``.venv`` (PyTorch / Transformers / PySide6) remains untouched.

Features:
- Connects strictly to the localhost ``127.0.0.1:<port>/v1`` server managed by
  ``LlamaServerManager``.
- Enforces RAM and GPU VRAM headroom guards before loading (via ``nvidia-smi`` when
  PyTorch is not imported, saving ~500 MB RAM).
- Sends OpenAI-compatible ``POST /v1/chat/completions`` payloads with configurable
  sampling parameters, optional ``tools`` (only when permitted), and
  ``parallel_tool_calls: false`` by default.
- Parses ``message.content``, ``message.reasoning_content``, ``message.tool_calls``,
  ``finish_reason``, ``usage``, and llama.cpp ``timings``.
- Always separates and strips ``<think>...</think>`` / ``reasoning_content`` so the
  UI receives only the clean final answer.
- Rejects malformed tool JSON cleanly via ``ToolCall.parse_error``.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from core.backends.base_backend import (
    BackendCancelledError,
    BackendError,
    BackendGenerateRequest,
    BackendGenerateResponse,
    BackendTimeoutError,
    ToolCall,
)
from core.gguf_inspector import compute_file_sha256
from core.llama_server_manager import (
    LlamaServerConfig,
    LlamaServerManager,
    LlamaServerStartupError,
)
from core.model_loader import (
    MemorySnapshot,
    ModelOOMError,
    ModelState,
    _measure_windows_ram_mb,
)
from core.prompt_manager import PromptManager

logger = logging.getLogger(__name__)

_THINK_EXTRACT_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def query_nvidia_smi_vram_mb(
    timeout_s: float = 5.0,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Query GPU (total, used, free) MiB via nvidia-smi without importing PyTorch."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            creationflags=creationflags,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None, None, None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return None, None, None
        total_mb = round(float(parts[0]), 2)
        used_mb = round(float(parts[1]), 2)
        free_mb = round(float(parts[2]), 2)
        return total_mb, used_mb, free_mb
    except Exception:
        return None, None, None


def measure_llama_memory_snapshot() -> MemorySnapshot:
    """Measure system RAM and GPU VRAM via nvidia-smi without touching PyTorch."""
    ram_total, ram_avail, ram_used = _measure_windows_ram_mb()
    vram_total, vram_used, vram_free = query_nvidia_smi_vram_mb()
    return MemorySnapshot(
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        ram_used_mb=ram_used,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        vram_allocated_mb=vram_used,
        vram_reserved_mb=vram_used,
        vram_peak_allocated_mb=vram_used,
    )


def strip_reasoning_from_content(
    raw_content: Optional[str],
    existing_reasoning: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Separate any <think>...</think> blocks from final user-facing content."""
    text = str(raw_content or "")
    reasoning_parts: list[str] = []
    if existing_reasoning and str(existing_reasoning).strip():
        reasoning_parts.append(str(existing_reasoning).strip())

    for match in _THINK_EXTRACT_RE.finditer(text):
        thought = match.group(1).strip()
        if thought:
            reasoning_parts.append(thought)
    cleaned = _THINK_EXTRACT_RE.sub("", text)

    # Defensively remove unclosed <think>... if generation hit max_tokens mid-thought
    unclosed = _UNCLOSED_THINK_RE.search(cleaned)
    if unclosed:
        tail_thought = unclosed.group(0).replace("<think>", "").strip()
        if tail_thought:
            reasoning_parts.append(tail_thought)
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)

    cleaned = cleaned.replace("</think>", "").strip()
    merged_reasoning = "\n".join(reasoning_parts).strip() or None
    return cleaned, merged_reasoning


def parse_tool_calls(raw_tool_calls: Any) -> tuple[ToolCall, ...]:
    """Parse OpenAI / llama.cpp tool_calls list and validate JSON arguments."""
    if not isinstance(raw_tool_calls, list):
        return ()

    parsed_calls: list[ToolCall] = []
    for idx, entry in enumerate(raw_tool_calls):
        if not isinstance(entry, dict):
            parsed_calls.append(
                ToolCall(
                    id=f"call_malformed_{idx}",
                    name="",
                    arguments_raw="",
                    arguments=None,
                    parse_error="Tool call entry is not a JSON object.",
                )
            )
            continue

        call_id = str(entry.get("id") or f"call_{uuid.uuid4().hex[:10]}").strip()
        fn_obj = entry.get("function") if isinstance(entry.get("function"), dict) else entry
        name = str(fn_obj.get("name") or "").strip()
        raw_args = fn_obj.get("arguments")

        if isinstance(raw_args, dict):
            parsed_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments_raw=json.dumps(raw_args, ensure_ascii=False),
                    arguments=dict(raw_args),
                    parse_error=None,
                )
            )
            continue

        if raw_args is None or raw_args == "":
            parsed_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments_raw="{}",
                    arguments={},
                    parse_error=None,
                )
            )
            continue

        raw_str = str(raw_args)
        try:
            decoded = json.loads(raw_str)
            if not isinstance(decoded, dict):
                parsed_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        arguments_raw=raw_str,
                        arguments=None,
                        parse_error="Tool arguments JSON must decode to an object.",
                    )
                )
            else:
                parsed_calls.append(
                    ToolCall(
                        id=call_id,
                        name=name,
                        arguments_raw=raw_str,
                        arguments=decoded,
                        parse_error=None,
                    )
                )
        except json.JSONDecodeError as exc:
            parsed_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments_raw=raw_str,
                    arguments=None,
                    parse_error=f"Invalid JSON in tool arguments: {exc.msg}",
                )
            )

    return tuple(parsed_calls)


def _default_http_post_json(
    host: str,
    port: int,
    path: str,
    payload: dict[str, Any],
    timeout_s: float,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[int, dict[str, Any]]:
    """POST JSON to localhost llama-server with cooperative cancel & timeout."""
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, int(port), timeout=max(1.0, float(timeout_s)))

    # Background cancel watcher closes the socket immediately if cancel_event fires
    stop_watcher = threading.Event()

    def _watch_cancel() -> None:
        if cancel_event is None:
            return
        while not stop_watcher.is_set():
            if cancel_event.is_set():
                try:
                    conn.close()
                except Exception:
                    pass
                return
            stop_watcher.wait(0.05)

    watcher: Optional[threading.Thread] = None
    if cancel_event is not None:
        watcher = threading.Thread(target=_watch_cancel, daemon=True)
        watcher.start()

    try:
        if cancel_event is not None and cancel_event.is_set():
            raise BackendCancelledError("Permintaan dibatalkan.")

        conn.request(
            "POST",
            path,
            body=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        status = int(resp.status)
    except (socket.timeout, TimeoutError) as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise BackendCancelledError("Permintaan dibatalkan.") from exc
        raise BackendTimeoutError(
            f"Permintaan ke llama-server melebihi batas waktu ({timeout_s:.1f} dtk)."
        ) from exc
    except OSError as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise BackendCancelledError("Permintaan dibatalkan.") from exc
        raise BackendError(f"Koneksi ke llama-server gagal: {exc}") from exc
    except http.client.HTTPException as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise BackendCancelledError("Permintaan dibatalkan.") from exc
        raise BackendError(f"Kesalahan HTTP llama-server: {exc}") from exc
    finally:
        stop_watcher.set()
        if watcher is not None:
            watcher.join(timeout=0.3)
        try:
            conn.close()
        except Exception:
            pass

    if cancel_event is not None and cancel_event.is_set():
        raise BackendCancelledError("Permintaan dibatalkan.")

    if not raw.strip():
        return status, {}
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise BackendError("Respons JSON dari llama-server bukan object.")
        return status, parsed
    except json.JSONDecodeError as exc:
        raise BackendError(f"Respons JSON dari llama-server tidak valid: {exc}") from exc


class LlamaCppBackend:
    """InferenceBackend powered by a local managed llama-server instance."""

    def __init__(
        self,
        server_manager: LlamaServerManager,
        *,
        active_model_id: str = "qwen35-4b-q4-k-m",
        base_model: str = "Qwen/Qwen3.5-4B",
        quantization: str = "Q4_K_M",
        model_path: Optional[str | Path] = None,
        model_sha256: Optional[str] = None,
        context_length: int = 4096,
        request_timeout_s: float = 120.0,
        min_free_ram_mb: float = 512.0,
        min_free_vram_mb: float = 1600.0,
        adaptive_ngl_fallbacks: tuple[int, ...] = (20, 16, 12),
        http_post_json: Optional[
            Callable[
                [str, int, str, dict[str, Any], float, Optional[threading.Event]],
                tuple[int, dict[str, Any]],
            ]
        ] = None,
        memory_probe: Optional[Callable[[], MemorySnapshot]] = None,
    ) -> None:
        self._manager = server_manager
        self._active_model_id = active_model_id.strip()
        self._base_model = base_model.strip()
        self._quantization = (quantization or "Q4_K_M").strip()
        self._model_path = (
            str(model_path).strip()
            if model_path is not None and str(model_path).strip()
            else server_manager.config.model_path
        )
        self._model_sha256 = (model_sha256 or "").strip() or None
        self._context_length = max(512, int(context_length))
        self._request_timeout_s = max(5.0, float(request_timeout_s))
        self._min_free_ram_mb = float(min_free_ram_mb)
        self._min_free_vram_mb = float(min_free_vram_mb)
        self._adaptive_ngl_fallbacks = tuple(int(x) for x in adaptive_ngl_fallbacks)
        self._http_post = http_post_json or _default_http_post_json
        self._memory_probe = memory_probe or measure_llama_memory_snapshot

        self._lock = threading.RLock()
        self._state: ModelState = ModelState.UNLOADED
        self._last_error: Optional[str] = None
        self._active_ngl: int = int(server_manager.config.n_gpu_layers)

    @classmethod
    def from_app_config(
        cls,
        config: Optional[dict[str, Any]] = None,
        *,
        project_root: Optional[Path] = None,
    ) -> "LlamaCppBackend":
        cfg = config or {}
        lc_cfg = cfg.get("llama_cpp", {}) if isinstance(cfg.get("llama_cpp"), dict) else {}
        reg_cfg = cfg.get("model_registry", {}) if isinstance(cfg.get("model_registry"), dict) else {}
        server_cfg = LlamaServerConfig.from_app_config(cfg)
        manager = LlamaServerManager(config=server_cfg, project_root=project_root)
        return cls(
            server_manager=manager,
            active_model_id=str(lc_cfg.get("model_alias", "qwen35-4b-q4-k-m")),
            base_model=str(lc_cfg.get("base_model", "Qwen/Qwen3.5-4B")),
            quantization=str(lc_cfg.get("quantization", "Q4_K_M")),
            model_path=server_cfg.model_path,
            model_sha256=server_cfg.expected_sha256,
            context_length=server_cfg.context_length,
            request_timeout_s=float(lc_cfg.get("request_timeout_s", 120.0)),
            min_free_ram_mb=float(reg_cfg.get("min_free_ram_mb", 512.0)),
            min_free_vram_mb=float(reg_cfg.get("min_free_vram_mb", 1600.0)),
        )

    @property
    def server_manager(self) -> LlamaServerManager:
        return self._manager

    @property
    def backend_name(self) -> str:
        return "llama.cpp"

    @property
    def state(self) -> ModelState:
        if self._state == ModelState.READY and not self._manager.is_process_alive:
            self._state = ModelState.UNLOADED
        return self._state

    @property
    def is_loaded(self) -> bool:
        return self._state == ModelState.READY and self._manager.is_process_alive

    @property
    def active_model_id(self) -> str:
        return self._active_model_id

    @property
    def base_model(self) -> str:
        return self._base_model

    @property
    def quantization(self) -> str:
        return self._quantization

    @property
    def device(self) -> str:
        ngl = self._manager.offloaded_layers
        if ngl is not None and ngl > 0:
            return f"cuda:0 (llama.cpp ngl={ngl})"
        return "cuda:0 (llama.cpp)"

    @property
    def dtype_name(self) -> str:
        return self._quantization

    @property
    def runtime_version(self) -> Optional[str]:
        return self._manager.runtime_version

    @property
    def model_sha256(self) -> Optional[str]:
        return self._model_sha256

    @property
    def adapter_sha256(self) -> Optional[str]:
        return None

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error or self._manager.last_error

    def configure_model(
        self,
        *,
        model_id: str,
        base_model: str,
        model_path: str | Path,
        quantization: Optional[str] = None,
        model_sha256: Optional[str] = None,
        context_length: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._active_model_id = model_id.strip()
            self._base_model = base_model.strip()
            self._model_path = str(model_path).strip()
            if quantization:
                self._quantization = quantization.strip()
            if model_sha256 is not None:
                self._model_sha256 = model_sha256.strip() or None
            if context_length is not None:
                self._context_length = max(512, int(context_length))

    def _check_memory_headroom(self) -> Optional[str]:
        snap = self._memory_probe()
        if (
            snap.vram_free_mb is not None
            and snap.vram_free_mb < self._min_free_vram_mb
        ):
            return (
                f"VRAM bebas tidak mencukupi untuk memuat Qwen3.5 GGUF "
                f"({snap.vram_free_mb:.0f} MiB bebas, minimum {self._min_free_vram_mb:.0f} MiB)."
            )
        if (
            snap.ram_available_mb is not None
            and snap.ram_available_mb < self._min_free_ram_mb
        ):
            return (
                f"RAM sistem bebas terlalu rendah untuk menjalankan llama-server "
                f"({snap.ram_available_mb:.0f} MiB bebas, minimum {self._min_free_ram_mb:.0f} MiB)."
            )
        return None

    def load(self) -> dict[str, Any]:
        """Start and health-check the local llama-server with memory guards."""
        with self._lock:
            if self.is_loaded and self._manager.is_healthy(timeout_s=1.5):
                return self._manager.status_summary()

            self._state = ModelState.LOADING
            self._last_error = None

            headroom_err = self._check_memory_headroom()
            if headroom_err is not None:
                self._state = ModelState.ERROR
                self._last_error = headroom_err
                raise ModelOOMError(headroom_err)

            # Compute SHA-256 once if not yet cached and local GGUF exists
            resolved_model = self._manager.resolve_path(self._model_path)
            if self._model_sha256 is None and resolved_model.is_file():
                try:
                    self._model_sha256 = compute_file_sha256(resolved_model)
                except OSError:
                    pass

            initial_ngl = int(self._manager.config.n_gpu_layers)
            ngl_candidates: list[int] = [initial_ngl]
            for fb_ngl in self._adaptive_ngl_fallbacks:
                if fb_ngl < initial_ngl and fb_ngl not in ngl_candidates:
                    ngl_candidates.append(fb_ngl)

            # Build launch attempt schedule: try configured mmproj_offload first, then CPU mmproj
            # before dropping LLM GPU layers if VRAM OOM happens with vision enabled.
            attempts: list[tuple[int, Optional[bool]]] = [(initial_ngl, None)]
            if (
                not self._manager.config.no_mmproj
                and self._manager.config.mmproj_path
                and self._manager.config.mmproj_offload
            ):
                attempts.append((initial_ngl, False))
            for fb_ngl in ngl_candidates[1:]:
                attempts.append((fb_ngl, False if not self._manager.config.no_mmproj else None))

            last_exc: Optional[Exception] = None
            for idx, (ngl, mm_offload) in enumerate(attempts):
                try:
                    start_kwargs: dict[str, Any] = {
                        "model_path": self._model_path,
                        "model_alias": self._active_model_id,
                        "context_length": self._context_length,
                        "n_gpu_layers": ngl,
                        "expected_sha256": None,
                    }
                    if mm_offload is not None:
                        start_kwargs["mmproj_offload"] = mm_offload
                    status = self._manager.start(**start_kwargs)
                    self._active_ngl = ngl
                    self._state = ModelState.READY
                    return status
                except LlamaServerStartupError as exc:
                    last_exc = exc
                    # Only try a lower GPU offload if logs explicitly indicate VRAM OOM
                    if (
                        idx + 1 < len(attempts)
                        and self._manager._detected_vram_oom_in_logs()
                    ):
                        next_ngl, next_mm = attempts[idx + 1]
                        logger.warning(
                            "llama-server VRAM OOM with -ngl %d (mmproj_offload=%s); retrying with -ngl %d (mmproj_offload=%s).",
                            ngl,
                            mm_offload,
                            next_ngl,
                            next_mm,
                        )
                        continue
                    break

            self._state = ModelState.ERROR
            self._last_error = str(last_exc) if last_exc is not None else "Gagal memulai llama-server."
            assert last_exc is not None
            raise last_exc

    def unload(self) -> MemorySnapshot:
        """Stop CASSANDRA's owned llama-server and measure freed memory."""
        with self._lock:
            self._manager.stop()
            self._state = ModelState.UNLOADED
            self._last_error = None
            return self._memory_probe()

    def health_check(self) -> tuple[bool, str]:
        if not self._manager.is_process_alive:
            return False, "llama-server stopped"
        ok, reason = self._manager.check_health(timeout_s=2.0)
        return ok, (
            f"llama-server ready ({self._active_model_id} @ {self._manager.api_base_url})"
            if ok
            else f"llama-server unhealthy ({reason})"
        )

    def status_summary(self) -> dict[str, Any]:
        srv = self._manager.status_summary()
        return {
            "state": self.state.value,
            "is_loaded": self.is_loaded,
            "model_id": self._base_model,
            "active_model_id": self._active_model_id,
            "runtime_backend": self.backend_name,
            "runtime_version": self.runtime_version,
            "quantization": self._quantization,
            "model_path": self._model_path,
            "model_sha256": self._model_sha256,
            "context_length": self._context_length,
            "device": self.device,
            "dtype": self._quantization,
            "adapter_path": None,
            "adapter_sha256": None,
            "server": srv,
            "last_error": self.last_error,
        }

    def generate(self, request: BackendGenerateRequest) -> BackendGenerateResponse:
        """Call POST /v1/chat/completions on the local llama-server."""
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise BackendCancelledError("Permintaan dibatalkan.")

        if not self.is_loaded:
            self.load()

        if request.cancel_event is not None and request.cancel_event.is_set():
            raise BackendCancelledError("Permintaan dibatalkan.")

        payload: dict[str, Any] = {
            "model": self._active_model_id,
            "messages": request.messages,
            "max_tokens": max(16, int(request.max_new_tokens)),
            "stream": False,
            "chat_template_kwargs": {
                "enable_thinking": bool(request.enable_thinking),
            },
        }
        if request.do_sample:
            payload["temperature"] = float(request.temperature)
            payload["top_p"] = float(request.top_p)
            payload["top_k"] = int(request.top_k)
        else:
            payload["temperature"] = 0.0

        if request.repetition_penalty and float(request.repetition_penalty) != 1.0:
            payload["repeat_penalty"] = float(request.repetition_penalty)
        if request.presence_penalty and float(request.presence_penalty) > 0.0:
            payload["presence_penalty"] = float(request.presence_penalty)
        if request.seed is not None:
            payload["seed"] = int(request.seed)

        if not request.reuse_prompt_cache:
            payload["cache_prompt"] = False
        if request.tools:
            payload["tools"] = request.tools
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = bool(request.parallel_tool_calls)

        timeout_s = (
            float(request.timeout_s)
            if request.timeout_s is not None
            else self._request_timeout_s
        )
        t0 = time.perf_counter()
        status_code, data = self._http_post(
            self._manager.host,
            self._manager.port,
            "/v1/chat/completions",
            payload,
            timeout_s,
            request.cancel_event,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if status_code != 200:
            err_detail = ""
            if isinstance(data.get("error"), dict):
                err_detail = str(data["error"].get("message") or data["error"].get("type") or "")
            elif data.get("error"):
                err_detail = str(data["error"])
            raise BackendError(
                f"llama-server mengembalikan HTTP {status_code}"
                + (f": {err_detail[:180]}" if err_detail else ".")
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise BackendError("Respons llama-server tidak memuat choices yang valid.")

        choice0 = choices[0]
        message = choice0.get("message")
        if not isinstance(message, dict):
            raise BackendError("Respons llama-server tidak memuat message yang valid.")

        finish_reason = str(choice0.get("finish_reason") or "stop")
        raw_content = message.get("content")
        raw_reasoning = message.get("reasoning_content")
        clean_content, extracted_reasoning = strip_reasoning_from_content(
            raw_content, raw_reasoning
        )
        tool_calls = parse_tool_calls(message.get("tool_calls"))

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}

        prompt_tokens = int(
            usage.get("prompt_tokens")
            if usage.get("prompt_tokens") is not None
            else timings.get("prompt_n", 0) or 0
        )
        generated_tokens = int(
            usage.get("completion_tokens")
            if usage.get("completion_tokens") is not None
            else timings.get("predicted_n", 0) or 0
        )

        tps: Optional[float] = None
        if timings.get("predicted_per_second") is not None:
            try:
                tps = round(float(timings["predicted_per_second"]), 2)
            except (TypeError, ValueError):
                tps = None
        if tps is None and generated_tokens > 0 and elapsed_ms > 0:
            tps = round(generated_tokens / (elapsed_ms / 1000.0), 2)

        snap = self._memory_probe()
        peak_vram_mb = snap.vram_allocated_mb

        return BackendGenerateResponse(
            content=PromptManager.strip_residual_think_tags(clean_content),
            reasoning_content=extracted_reasoning,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            latency_ms=round(elapsed_ms, 2),
            tokens_per_second=tps,
            peak_vram_mb=peak_vram_mb,
            device=self.device,
            dtype=self._quantization,
            runtime_backend=self.backend_name,
            runtime_version=self.runtime_version,
            model_sha256=self._model_sha256,
            thinking_disabled=not bool(request.enable_thinking),
            timings=dict(timings),
        )
