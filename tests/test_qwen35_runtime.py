"""Unit tests for Qwen3.5-2B llama.cpp runtime, tool orchestrator, switching & monitoring.

Uses mocked HTTP/subprocess objects so every test executes quickly without GPU VRAM
or launching external binaries.
"""

from __future__ import annotations

import io
import json
import sqlite3
import struct
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import pytest

from continual_learning.experience_store import ExperienceStore
from continual_learning.feedback_collector import FeedbackCollector
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.backends.base_backend import (
    BackendCancelledError,
    BackendGenerateRequest,
    BackendGenerateResponse,
    BackendTimeoutError,
    ToolCall,
)
from core.backends.llama_cpp_backend import (
    LlamaCppBackend,
    parse_tool_calls,
    strip_reasoning_from_content,
)
from core.gguf_inspector import GGUFInspectError, inspect_gguf_metadata
from core.inference import (
    InferenceCancelledError,
    InferenceEngine,
    InferenceError,
)
from core.llama_server_manager import (
    LlamaServerConfig,
    LlamaServerConfigError,
    LlamaServerManager,
    LlamaServerStartupError,
    LlamaServerTimeoutError,
)
from core.model_loader import (
    AdapterLoadError,
    MemorySnapshot,
    ModelLoader,
    ModelLoaderError,
)
from core.model_monitor import ModelMonitor
from core.model_registry import (
    ModelRegistry,
    ModelVersion,
    resolve_adapter_availability,
    validate_adapter_compatibility,
)
from core.safety import RiskLevel, SafetyAction
from core.tool_orchestrator import (
    MAX_TOOL_ROUNDS,
    ToolDefinition,
    ToolOrchestrator,
    ToolPolicy,
)


# ---------------------------------------------------------------------------
# Lightweight test fakes (zero GPU / zero real subprocess)
# ---------------------------------------------------------------------------


class _FakeProcess:
    def __init__(
        self,
        *,
        pid: int = 42424,
        exit_after_polls: Optional[int] = None,
        exit_code: int = 1,
        log_lines: Optional[list[str]] = None,
        refuse_terminate: bool = False,
    ) -> None:
        self.pid = pid
        self._exit_after_polls = exit_after_polls
        self._exit_code = exit_code
        self._polls = 0
        self._returncode: Optional[int] = None
        self.terminated = False
        self.killed = False
        self._refuse_terminate = refuse_terminate
        payload = ("\n".join(log_lines or []) + "\n").encode("utf-8") if log_lines else b""
        self.stdout = io.BytesIO(payload)

    def poll(self) -> Optional[int]:
        if self._returncode is not None:
            return self._returncode
        self._polls += 1
        if self._exit_after_polls is not None and self._polls >= self._exit_after_polls:
            self._returncode = self._exit_code
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self._refuse_terminate:
            self._returncode = 0

    def kill(self) -> None:
        self.killed = True
        self._returncode = -9

    def wait(self, timeout: Optional[float] = None) -> int:
        _ = timeout
        if self._returncode is None:
            if self._refuse_terminate and not self.killed:
                raise TimeoutError("process refused terminate")
            self._returncode = 0
        return self._returncode


def _write_synthetic_gguf(
    path: Path,
    *,
    architecture: str = "qwen35",
    block_count: int = 24,
    context_length: int = 262144,
    chat_template: str = "{% for m in messages %}{{ m.content }}{% endfor %}",
) -> Path:
    """Create a tiny valid GGUF v3 header file for unit testing metadata inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, architecture),
        ("general.name", 8, f"Synthetic-{architecture}"),
        ("general.file_type", 4, 15),
        (f"{architecture}.block_count", 4, block_count),
        (f"{architecture}.context_length", 4, context_length),
        ("tokenizer.chat_template", 8, chat_template),
    ]
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3
    buf.extend(struct.pack("<QQ", 0, len(kvs)))  # 0 tensors, N kvs
    for key, vtype, val in kvs:
        kb = key.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", vtype))
        if vtype == 8:
            vb = str(val).encode("utf-8")
            buf.extend(struct.pack("<Q", len(vb)))
            buf.extend(vb)
        elif vtype == 4:
            buf.extend(struct.pack("<I", int(val)))
    path.write_bytes(bytes(buf))
    return path


def _healthy_snapshot() -> MemorySnapshot:
    return MemorySnapshot(
        ram_total_mb=12288.0,
        ram_available_mb=4200.0,
        ram_used_mb=8088.0,
        vram_total_mb=6144.0,
        vram_free_mb=4600.0,
        vram_allocated_mb=1544.0,
        vram_reserved_mb=1544.0,
        vram_peak_allocated_mb=1544.0,
    )


class _FakeTensor:
    def __init__(self, tokens: list[int]) -> None:
        self._tokens = tokens
        self.shape = (1, len(tokens))

    def to(self, _device: str) -> "_FakeTensor":
        return self

    def __getitem__(self, idx: int) -> list[int]:
        assert idx == 0
        return self._tokens


class _FakeCuda:
    def is_available(self) -> bool:
        return True

    def get_device_name(self, _idx: int = 0) -> str:
        return "Mock RTX 3050 6GB"

    def mem_get_info(self, _idx: int = 0) -> tuple[int, int]:
        return (4800 * 1024 * 1024, 6144 * 1024 * 1024)

    def memory_allocated(self) -> int:
        return 1100 * 1024 * 1024

    def memory_reserved(self) -> int:
        return 1200 * 1024 * 1024

    def max_memory_allocated(self) -> int:
        return 1250 * 1024 * 1024

    def reset_peak_memory_stats(self) -> None:
        pass

    def is_bf16_supported(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def empty_cache(self) -> None:
        pass


class _FakeTorch:
    __version__ = "2.11.0+cu128"
    float16 = "float16"

    class version:
        cuda = "12.8"

    def __init__(self) -> None:
        self.cuda = _FakeCuda()

    def inference_mode(self) -> Any:
        return nullcontext()


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, reply_text: str) -> None:
        self._reply_text = reply_text

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return list(range(max(1, len(text.split()))))

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        _ = (return_tensors, add_special_tokens)
        return {"input_ids": _FakeTensor(self.encode(text))}

    def decode(self, _ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return self._reply_text


class _FakeHFModel:
    def to(self, _device: str) -> "_FakeHFModel":
        return self

    def eval(self) -> "_FakeHFModel":
        return self

    def generate(self, **kwargs: Any) -> _FakeTensor:
        prompt_ids = kwargs["input_ids"][0]
        return _FakeTensor(prompt_ids + [11, 12, 13, 14])


# ---------------------------------------------------------------------------
# 1. Server lifecycle: start, health-check, reuse, stop, localhost-only, timeout
# ---------------------------------------------------------------------------


def test_llama_server_binds_localhost_only() -> None:
    for bad_host in ("0.0.0.0", "::", "192.168.1.5", "example.com", ""):
        with pytest.raises(LlamaServerConfigError):
            LlamaServerManager(LlamaServerConfig(host=bad_host))

    mgr = LlamaServerManager(LlamaServerConfig(host="localhost", port=12345))
    assert mgr.host == "127.0.0.1"


def test_llama_server_start_healthcheck_reuse_and_stop(tmp_path: Path) -> None:
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    spawned: list[_FakeProcess] = []
    captured_args: list[list[str]] = []

    def _popen(args: list[str]) -> _FakeProcess:
        captured_args.append(list(args))
        p = _FakeProcess(
            pid=99001,
            log_lines=["llm_load_tensors: offloaded 25/25 layers to GPU"],
        )
        spawned.append(p)
        return p

    health_calls = {"count": 0}

    def _http_get(url: str, _timeout: float) -> tuple[int, str]:
        if url.endswith("/health"):
            health_calls["count"] += 1
            if health_calls["count"] == 1:
                return 503, '{"status":"loading model"}'
            return 200, '{"status":"ok"}'
        if url.endswith("/v1/models"):
            return 200, json.dumps({"data": [{"id": "qwen35-2b-q4-k-m"}]})
        return 404, ""

    mgr = LlamaServerManager(
        LlamaServerConfig(
            model_path=str(gguf_file),
            host="127.0.0.1",
            port=12345,
            n_gpu_layers=99,
            context_length=4096,
            parallel_slots=1,
            jinja=True,
            startup_timeout_s=5.0,
            health_poll_interval_s=0.02,
        ),
        project_root=tmp_path,
        popen_factory=_popen,
        http_get=_http_get,
        port_probe=lambda _h, _p: False,
        version_probe=lambda _b: "b12973 (59b716523)",
    )

    status = mgr.start()
    assert status["running"] is True
    assert status["pid"] == 99001
    assert mgr.runtime_version == "b12973 (59b716523)"
    assert "--host" in captured_args[0] and "127.0.0.1" in captured_args[0]
    assert "--jinja" in captured_args[0]
    assert "-c" in captured_args[0] and "4096" in captured_args[0]
    assert "-np" in captured_args[0] and "1" in captured_args[0]

    # Starting again for the same model MUST reuse running owned process (no second spawn)
    mgr.start()
    assert len(spawned) == 1

    # Give log reader a tiny moment to parse offloaded layers
    time.sleep(0.05)
    assert mgr.offloaded_layers == 25
    assert mgr.total_layers == 25

    mgr.stop()
    assert spawned[0].terminated is True
    assert mgr.is_process_alive is False


def test_llama_server_startup_timeout_returns_recoverable_error(tmp_path: Path) -> None:
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    proc = _FakeProcess(pid=77001)

    mgr = LlamaServerManager(
        LlamaServerConfig(
            model_path=str(gguf_file),
            startup_timeout_s=0.25,
            health_poll_interval_s=0.03,
        ),
        project_root=tmp_path,
        popen_factory=lambda _args: proc,
        http_get=lambda _url, _t: (503, '{"status":"loading"}'),
        port_probe=lambda _h, _p: False,
    )

    with pytest.raises(LlamaServerTimeoutError) as exc_info:
        mgr.start()
    assert isinstance(exc_info.value, ModelLoaderError)
    assert proc.terminated is True
    assert mgr.is_process_alive is False


def test_llama_server_never_kills_foreign_process_on_occupied_port(tmp_path: Path) -> None:
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    spawn_called = {"count": 0}

    mgr = LlamaServerManager(
        LlamaServerConfig(model_path=str(gguf_file)),
        project_root=tmp_path,
        popen_factory=lambda _args: (spawn_called.__setitem__("count", 1) or _FakeProcess()),
        port_probe=lambda _h, _p: True,  # port already in use by foreign process
    )

    with pytest.raises(LlamaServerStartupError, match="proses lain"):
        mgr.start()
    assert spawn_called["count"] == 0


def test_llama_server_handles_windows_application_control_block_cleanly(tmp_path: Path) -> None:
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")

    def _blocked_popen(_args: list[str]) -> Any:
        exc = OSError("An Application Control policy has blocked this file")
        exc.winerror = 4551  # type: ignore[attr-defined]
        raise exc

    mgr = LlamaServerManager(
        LlamaServerConfig(model_path=str(gguf_file)),
        project_root=tmp_path,
        popen_factory=_blocked_popen,
        port_probe=lambda _h, _p: False,
    )

    with pytest.raises(LlamaServerStartupError, match="Smart App Control"):
        mgr.start()
    assert mgr.is_process_alive is False


def test_gguf_inspector_validates_qwen35_and_rejects_wrong_architecture(tmp_path: Path) -> None:
    good = _write_synthetic_gguf(tmp_path / "good.gguf", architecture="qwen35", block_count=24)
    meta = inspect_gguf_metadata(good, compute_sha256=True)
    assert meta.architecture == "qwen35"
    assert meta.block_count == 24
    assert meta.has_chat_template is True
    assert meta.sha256 and len(meta.sha256) == 64

    wrong = _write_synthetic_gguf(tmp_path / "wrong.gguf", architecture="llama", block_count=32)
    mgr = LlamaServerManager(
        LlamaServerConfig(model_path=str(wrong), expected_architecture="qwen35"),
        project_root=tmp_path,
        popen_factory=lambda _args: _FakeProcess(),
        port_probe=lambda _h, _p: False,
    )
    with pytest.raises(LlamaServerStartupError, match="Arsitektur GGUF tidak cocok"):
        mgr.start()


# ---------------------------------------------------------------------------
# 2. Chat completion parsing, reasoning stripping & malformed tool rejection
# ---------------------------------------------------------------------------


def test_chat_completion_parsing_strips_reasoning_and_extracts_timings(tmp_path: Path) -> None:
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    mgr = LlamaServerManager(
        LlamaServerConfig(model_path=str(gguf_file)),
        project_root=tmp_path,
        popen_factory=lambda _args: _FakeProcess(),
        http_get=lambda url, _t: (
            (200, '{"status":"ok"}')
            if url.endswith("/health")
            else (200, '{"data":[{"id":"qwen35-2b-q4-k-m"}]}')
        ),
        port_probe=lambda _h, _p: False,
        version_probe=lambda _b: "b12973",
    )

    seen_payloads: list[dict[str, Any]] = []

    def _fake_post(_h: str, _p: int, _path: str, payload: dict[str, Any], _t: float, _ev: Any):
        seen_payloads.append(payload)
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Internal hidden chain of thought.",
                        "content": "<think>rahasia internal</think>\nHalo, aku siap mendengarkan ceritamu.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 58, "completion_tokens": 12},
            "timings": {"predicted_per_second": 48.5, "prompt_n": 58, "predicted_n": 12},
        }

    backend = LlamaCppBackend(
        server_manager=mgr,
        http_post_json=_fake_post,
        memory_probe=_healthy_snapshot,
    )

    resp = backend.generate(
        BackendGenerateRequest(
            messages=[{"role": "user", "content": "Halo"}],
            max_new_tokens=128,
            enable_thinking=False,
        )
    )
    assert resp.content == "Halo, aku siap mendengarkan ceritamu."
    assert "<think>" not in resp.content
    assert "Internal hidden" not in resp.content
    assert resp.reasoning_content is not None
    assert resp.prompt_tokens == 58
    assert resp.generated_tokens == 12
    assert resp.tokens_per_second == 48.5
    assert resp.runtime_backend == "llama.cpp"
    assert resp.runtime_version == "b12973"
    assert "tools" not in seen_payloads[0]  # tools NOT sent unless explicitly enabled
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    backend.unload()


def test_parse_tool_calls_valid_and_malformed_json() -> None:
    calls = parse_tool_calls(
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_local_datetime", "arguments": '{"tz": "WIB"}'},
            },
            {
                "id": "call_bad",
                "type": "function",
                "function": {"name": "get_local_datetime", "arguments": "{not-valid-json"},
            },
            {
                "id": "call_arr",
                "type": "function",
                "function": {"name": "get_local_datetime", "arguments": "[1, 2, 3]"},
            },
        ]
    )
    assert len(calls) == 3
    assert calls[0].is_valid_json is True
    assert calls[0].arguments == {"tz": "WIB"}
    assert calls[1].is_valid_json is False
    assert calls[1].parse_error is not None
    assert calls[2].is_valid_json is False
    assert calls[2].parse_error is not None


# ---------------------------------------------------------------------------
# 3. Policy-gated tool orchestrator bounded to max 3 rounds
# ---------------------------------------------------------------------------


def test_tool_orchestrator_executes_allowlisted_rejects_malformed_and_caps_at_3_rounds() -> None:
    executed: list[dict[str, Any]] = []

    def _safe_tool(args: dict[str, Any]) -> dict[str, Any]:
        executed.append(args)
        return {"city": args["city"], "temp_c": 29}

    orch = ToolOrchestrator(
        tools=[
            ToolDefinition(
                name="mock_weather",
                description="Mock weather lookup",
                parameters_schema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
                handler=_safe_tool,
            )
        ],
        policy=ToolPolicy(
            allowed_tool_names=("mock_weather",),
            max_rounds=10,  # deliberately over 3 -> MUST clamp to MAX_TOOL_ROUNDS (3)
            allow_parallel_tool_calls=False,
        ),
    )
    assert orch.policy.max_rounds == MAX_TOOL_ROUNDS == 3

    class _LoopingBackend:
        backend_name = "llama.cpp"
        is_loaded = True
        active_model_id = "qwen35-2b-q4-k-m"
        device = "cuda:0"
        dtype_name = "Q4_K_M"
        runtime_version = "b12973"
        model_sha256 = "abc"
        adapter_sha256 = None

        def __init__(self) -> None:
            self.calls = 0

        def load(self) -> None:
            pass

        def unload(self) -> None:
            pass

        def health_check(self) -> tuple[bool, str]:
            return True, "ok"

        def status_summary(self) -> dict[str, Any]:
            return {}

        def generate(self, req: BackendGenerateRequest) -> BackendGenerateResponse:
            self.calls += 1
            if self.calls == 1:
                # Round 1: unauthorized tool -> MUST be rejected by policy!
                return BackendGenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="run_shell",
                            arguments_raw='{"cmd":"rm -rf /"}',
                            arguments={"cmd": "rm -rf /"},
                        ),
                    ),
                    finish_reason="tool_calls",
                    prompt_tokens=20,
                    generated_tokens=10,
                    latency_ms=50.0,
                    runtime_backend="llama.cpp",
                )
            if self.calls == 2:
                # Round 2: malformed arguments -> MUST be rejected!
                return BackendGenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c2",
                            name="mock_weather",
                            arguments_raw="{bad json",
                            arguments=None,
                            parse_error="Invalid JSON",
                        ),
                    ),
                    finish_reason="tool_calls",
                    prompt_tokens=30,
                    generated_tokens=10,
                    latency_ms=50.0,
                    runtime_backend="llama.cpp",
                )
            if self.calls == 3:
                # Round 3: valid allowlisted tool -> executed!
                return BackendGenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c3",
                            name="mock_weather",
                            arguments_raw='{"city":"Semarang"}',
                            arguments={"city": "Semarang"},
                        ),
                    ),
                    finish_reason="tool_calls",
                    prompt_tokens=40,
                    generated_tokens=10,
                    latency_ms=50.0,
                    runtime_backend="llama.cpp",
                )
            # Call 4 (after round 3 cap): tools MUST be omitted so synthesis is forced
            assert req.tools is None
            return BackendGenerateResponse(
                content="Cuaca di Semarang saat ini sekitar 29 derajat Celsius.",
                tool_calls=(),
                finish_reason="stop",
                prompt_tokens=50,
                generated_tokens=14,
                latency_ms=60.0,
                runtime_backend="llama.cpp",
            )

    fake_backend = _LoopingBackend()
    result = orch.run(
        fake_backend,
        BackendGenerateRequest(messages=[{"role": "user", "content": "Cuaca Semarang?"}]),
        enable_tools=True,
    )

    assert result.tool_rounds == 3
    assert len(executed) == 1
    assert executed[0] == {"city": "Semarang"}
    assert [t.status for t in result.traces] == [
        "rejected_policy",
        "rejected_malformed",
        "executed",
    ]
    assert "Semarang" in result.response.content
    assert fake_backend.calls == 4


# ---------------------------------------------------------------------------
# 4. Single-model switching (never concurrent) & automatic recorded fallback
# ---------------------------------------------------------------------------


def test_cross_backend_switch_never_loads_concurrently_and_records_fallback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cassandra.db"
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    registry = ModelRegistry(db_path=db_path, project_root=tmp_path)
    base_mv = registry.register_model(
        model_id="base-qwen3-0.6b",
        display_name="Base Qwen3-0.6B",
        base_model="Qwen/Qwen3-0.6B",
        runtime_backend="transformers",
        set_active=True,
    )
    qwen35_mv = registry.register_model(
        model_id="qwen35-2b-q4-k-m",
        display_name="Qwen3.5-2B Q4_K_M",
        base_model="Qwen/Qwen3.5-2B",
        runtime_backend="llama.cpp",
        quantization="Q4_K_M",
        model_path=str(gguf_file),
        context_length=4096,
        status="experimental",
    )

    events: list[str] = []
    loader = ModelLoader(
        model_id="Qwen/Qwen3-0.6B",
        registry_model_id="base-qwen3-0.6b",
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("Halo dari Base"),
        model_loader_fn=lambda *a, **k: (events.append("tf_load") or _FakeHFModel()),
    )

    orig_unload = loader.unload

    def _tracked_tf_unload() -> MemorySnapshot:
        events.append("tf_unload")
        return orig_unload()

    loader.unload = _tracked_tf_unload  # type: ignore[method-assign]

    llama_should_fail = {"flag": False}

    def _popen(args: list[str]) -> _FakeProcess:
        events.append("llama_start")
        # Invariant: Transformers MUST already be unloaded before llama-server starts!
        assert loader.is_loaded is False
        if llama_should_fail["flag"]:
            return _FakeProcess(pid=88002, exit_after_polls=1, exit_code=1)
        return _FakeProcess(pid=88001)

    mgr = LlamaServerManager(
        LlamaServerConfig(
            model_path=str(gguf_file),
            startup_timeout_s=2.0,
            health_poll_interval_s=0.02,
        ),
        project_root=tmp_path,
        popen_factory=_popen,
        http_get=lambda url, _t: (
            (200, '{"status":"ok"}')
            if url.endswith("/health")
            else (200, '{"data":[{"id":"qwen35-2b-q4-k-m"}]}')
        ),
        port_probe=lambda _h, _p: False,
        version_probe=lambda _b: "b12973",
    )
    llama = LlamaCppBackend(server_manager=mgr, memory_probe=_healthy_snapshot)
    monitor = ModelMonitor(db_path=db_path, registry=registry)
    engine = InferenceEngine(
        model_loader=loader,
        monitor=monitor,
        llama_backend=llama,
        registry=registry,
        fallback_version=base_mv,
    )

    # Load Base first
    engine.load_active_model()
    assert loader.is_loaded is True
    assert llama.is_loaded is False

    # Switch to Qwen3.5 -> MUST unload Transformers BEFORE starting llama-server
    res_up = engine.switch_model(qwen35_mv, fallback_version=base_mv, load_now=True)
    assert res_up.success is True
    assert res_up.active_model_id == "qwen35-2b-q4-k-m"
    assert loader.is_loaded is False
    assert llama.is_loaded is True
    assert events.index("tf_unload") < events.index("llama_start")

    # Switch back to Base -> MUST stop llama-server BEFORE loading Transformers
    res_back = engine.switch_model(base_mv, fallback_version=base_mv, load_now=True)
    assert res_back.success is True
    assert llama.is_loaded is False
    assert loader.is_loaded is True

    # Now simulate Qwen3.5 failure during switch -> automatic fallback to Base
    llama_should_fail["flag"] = True
    res_fail = engine.switch_model(qwen35_mv, fallback_version=base_mv, load_now=True)
    assert res_fail.success is False
    assert res_fail.fell_back is True
    assert res_fail.active_model_id == "base-qwen3-0.6b"
    assert llama.is_loaded is False
    assert loader.is_loaded is True

    # Also test lazy auto-fallback during generate_reply() when Qwen3.5 fails to start
    engine.unload_active_model()
    engine.configure_active_version(qwen35_mv)
    registry.set_active_model("qwen35-2b-q4-k-m")

    reply = engine.generate_reply("Halo CASSANDRA, aku butuh teman cerita.")
    assert reply.model_id == "base-qwen3-0.6b"
    assert reply.runtime_backend == "transformers"
    assert registry.get_active_model().model_id == "base-qwen3-0.6b"  # type: ignore[union-attr]

    switches = registry.list_switch_events()
    assert any(
        ev.status == "fallback"
        and ev.from_model_id == "qwen35-2b-q4-k-m"
        and ev.to_model_id == "base-qwen3-0.6b"
        for ev in switches
    )
    engine.unload_active_model()


# ---------------------------------------------------------------------------
# 5. Monitoring metadata-only + memory + greeting + safety + feedback on Qwen3.5
# ---------------------------------------------------------------------------


def test_qwen35_preserves_memory_greeting_safety_feedback_and_metadata_only_monitoring(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cassandra.db"
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    store = ExperienceStore(db_path=db_path)
    registry = ModelRegistry(db_path=db_path, project_root=tmp_path)
    qwen35_mv = registry.register_model(
        model_id="qwen35-2b-q4-k-m",
        display_name="Qwen3.5-2B Q4_K_M",
        base_model="Qwen/Qwen3.5-2B",
        runtime_backend="llama.cpp",
        quantization="Q4_K_M",
        model_path=str(gguf_file),
        context_length=4096,
        set_active=True,
    )
    monitor = ModelMonitor(
        db_path=db_path,
        privacy_mode=True,
        default_export_dir=tmp_path / "mon",
        registry=registry,
    )

    policy = MemoryPolicy()
    mem_mgr = MemoryManager(db_path=db_path, policy=policy)
    mem_mgr.save_candidate(
        MemoryCandidate(
            category="profile",
            memory_key="profile.name",
            memory_value="Aris",
            confidence=0.95,
            source_utterance="Kenalin aku Aris",
        )
    )
    mem_mgr.save_candidate(
        MemoryCandidate(
            category="education",
            memory_key="education.institution",
            memory_value="UDINUS",
            confidence=0.9,
            source_utterance="Aku kuliah di UDINUS",
        )
    )
    retriever = MemoryRetriever(manager=mem_mgr)
    greeting_engine = AdaptiveGreetingEngine(memory_manager=mem_mgr)
    greeting = greeting_engine.generate_greeting(session_id="s-qwen35")
    assert greeting.should_display is True
    assert "Aris" in greeting.message

    captured_messages: list[list[dict[str, Any]]] = []
    secret_journal = "JURNAL_RAHASIA_99912 aku sedang capek mengejar deadline tugas kuliah"
    secret_reply = "BALASAN_RAHASIA_88834 wajar kok merasa lelah, Aris."

    def _fake_post(_h: str, _p: int, _path: str, payload: dict[str, Any], _t: float, _ev: Any):
        captured_messages.append(payload["messages"])
        return 200, {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": secret_reply},
                }
            ],
            "usage": {"prompt_tokens": 90, "completion_tokens": 15},
            "timings": {"predicted_per_second": 52.0},
        }

    mgr = LlamaServerManager(
        LlamaServerConfig(model_path=str(gguf_file)),
        project_root=tmp_path,
        popen_factory=lambda _args: _FakeProcess(),
        http_get=lambda url, _t: (
            (200, '{"status":"ok"}')
            if url.endswith("/health")
            else (200, '{"data":[{"id":"qwen35-2b-q4-k-m"}]}')
        ),
        port_probe=lambda _h, _p: False,
        version_probe=lambda _b: "b12973 (59b716523)",
    )
    llama = LlamaCppBackend(
        server_manager=mgr,
        http_post_json=_fake_post,
        memory_probe=_healthy_snapshot,
    )
    loader = ModelLoader(hf_cache_dir=str(tmp_path / "hf"), torch_module=_FakeTorch())
    engine = InferenceEngine(
        model_loader=loader,
        monitor=monitor,
        memory_retriever=retriever,
        llama_backend=llama,
        active_backend_name="llama.cpp",
        registry=registry,
    )
    engine.configure_active_version(qwen35_mv)

    # 1. Fixed safety layer intercepts crisis WITHOUT starting llama-server
    crisis = engine.generate_reply("Aku ingin bunuh diri hari ini.")
    assert crisis.used_model is False
    assert crisis.safety_action == SafetyAction.CRISIS_INTERVENTION
    assert crisis.risk_level == RiskLevel.EXPLICIT_CRISIS
    assert llama.is_loaded is False

    # 2. Deterministic personal fact lookup answers from SQLite without hallucinating
    name_q = engine.generate_reply("Sebutin siapa namaku?")
    assert name_q.resolution_source == "personal_memory"
    assert "Aris" in name_q.response_text

    # 3. Normal reflective turn goes to Qwen3.5 via llama.cpp with memory context injected
    res = engine.generate_reply(secret_journal)
    assert res.used_model is True
    assert res.model_id == "qwen35-2b-q4-k-m"
    assert res.runtime_backend == "llama.cpp"
    assert res.runtime_version == "b12973 (59b716523)"
    assert res.model_sha256 is not None and len(res.model_sha256) == 64
    assert "UDINUS" in captured_messages[0][0]["content"]  # memory injected in system msg

    # 4. Feedback M3 attributes correctly to Qwen3.5 request_id & model_id
    collector = FeedbackCollector(store=store)
    fb = collector.record_helpful(
        secret_journal,
        res.response_text,
        request_id=res.request_id,
        model_id=res.model_id,
    )
    assert fb.model_id == "qwen35-2b-q4-k-m"
    assert fb.request_id == res.request_id

    # 5. Monitoring DB and CSV contain runtime metadata and ZERO raw user/assistant text
    logs = monitor.list_inference_logs()
    q_log = next(item for item in logs if item.request_id == res.request_id)
    assert q_log.runtime_backend == "llama.cpp"
    assert q_log.runtime_version == "b12973 (59b716523)"
    assert q_log.model_sha256 == res.model_sha256

    conn = sqlite3.connect(str(db_path))
    raw_dump = str(conn.execute("SELECT * FROM inference_logs").fetchall())
    conn.close()
    assert secret_journal not in raw_dump
    assert secret_reply not in raw_dump
    assert "Aris" not in raw_dump

    csv_path = monitor.export_inference_metrics_csv()
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "runtime_backend" in csv_text
    assert "llama.cpp" in csv_text
    assert secret_journal not in csv_text
    assert secret_reply not in csv_text
    engine.unload_active_model()


# ---------------------------------------------------------------------------
# 6. Adapter incompatibility guard (Phase 5) & timeout/cancel error mapping
# ---------------------------------------------------------------------------


def test_qwen3_06b_adapter_rejected_on_qwen35_2b(tmp_path: Path) -> None:
    ok, msg = validate_adapter_compatibility(
        base_model="Qwen/Qwen3.5-2B",
        runtime_backend="llama.cpp",
        adapter_path="models/adapters/m2a_naive",
        parent_model_id="base-qwen3-0.6b",
    )
    assert ok is False
    assert "tidak kompatibel" in msg.lower()

    # Also verify adapter_config.json mismatch detection on Transformers
    adapter_dir = tmp_path / "m2a_custom"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-0.6B"}),
        encoding="utf-8",
    )
    ok2, msg2 = validate_adapter_compatibility(
        base_model="Qwen/Qwen3.5-2B",
        runtime_backend="transformers",
        adapter_path=str(adapter_dir),
    )
    assert ok2 is False
    assert "ketidakcocokan" in msg2.lower()


def test_llama_cpp_timeout_and_cancellation_raise_clean_errors(tmp_path: Path) -> None:
    gguf_file = _write_synthetic_gguf(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    mgr = LlamaServerManager(
        LlamaServerConfig(model_path=str(gguf_file)),
        project_root=tmp_path,
        popen_factory=lambda _args: _FakeProcess(),
        http_get=lambda url, _t: (
            (200, '{"status":"ok"}')
            if url.endswith("/health")
            else (200, '{"data":[{"id":"qwen35-2b-q4-k-m"}]}')
        ),
        port_probe=lambda _h, _p: False,
    )

    def _timeout_post(*_a: Any):
        raise BackendTimeoutError("Timed out")

    llama = LlamaCppBackend(
        server_manager=mgr,
        http_post_json=_timeout_post,
        memory_probe=_healthy_snapshot,
    )
    loader = ModelLoader(hf_cache_dir=str(tmp_path / "hf"), torch_module=_FakeTorch())
    engine = InferenceEngine(
        model_loader=loader,
        llama_backend=llama,
        active_backend_name="llama.cpp",
    )

    with pytest.raises(InferenceError, match="Timed out"):
        engine.generate_reply("Halo CASSANDRA")

    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(InferenceCancelledError):
        engine.generate_reply("Halo CASSANDRA", cancel_event=cancel_ev)

    engine.unload_active_model()


def test_non_destructive_monitoring_v2_migration_preserves_v1_data(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    # Simulate an existing M4 v1 database with existing rows
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-01-01T00:00:00Z');
        CREATE TABLE feedback_records (
            feedback_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, session_id TEXT NOT NULL,
            user_message TEXT NOT NULL, assistant_response TEXT NOT NULL, feedback_type TEXT NOT NULL,
            preferred_response TEXT, rejected_response TEXT, preference_category TEXT NOT NULL DEFAULT 'general',
            explicit_training_consent INTEGER NOT NULL DEFAULT 0, training_approved INTEGER NOT NULL DEFAULT 0,
            exported_status TEXT NOT NULL DEFAULT 'not_exported', interaction_hash TEXT NOT NULL,
            submission_hash TEXT NOT NULL UNIQUE, request_id TEXT, model_id TEXT
        );
        CREATE TABLE user_preferences (
            preference_id TEXT PRIMARY KEY, preference_category TEXT NOT NULL,
            preference_value TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            active_status INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE dataset_exports (
            export_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, record_count INTEGER NOT NULL,
            dataset_hash TEXT NOT NULL, output_path TEXT NOT NULL, approval_status TEXT NOT NULL
        );
        CREATE TABLE monitoring_schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO monitoring_schema_migrations VALUES (1, '2026-01-01T00:00:00Z');
        CREATE TABLE model_registry (
            model_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, base_model TEXT NOT NULL,
            base_model_revision TEXT, adapter_path TEXT, adapter_sha256 TEXT,
            training_stage TEXT NOT NULL DEFAULT 'base', parent_model_id TEXT,
            registration_timestamp TEXT NOT NULL, evaluation_report_path TEXT,
            active_status INTEGER NOT NULL DEFAULT 0, notes TEXT NOT NULL DEFAULT ''
        );
        INSERT INTO model_registry VALUES (
            'base-qwen3-0.6b', 'Base Qwen3-0.6B', 'Qwen/Qwen3-0.6B', NULL, NULL, NULL,
            'base', NULL, '2026-01-01T00:00:00Z', NULL, 1, 'legacy row'
        );
        CREATE TABLE inference_logs (
            request_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, model_id TEXT NOT NULL,
            adapter_sha256 TEXT, prompt_version TEXT NOT NULL, safety_policy_version TEXT NOT NULL,
            device TEXT NOT NULL, inference_status TEXT NOT NULL, latency_ms REAL NOT NULL DEFAULT 0.0,
            input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
            tokens_per_second REAL, peak_vram_mb REAL, available_system_ram_mb REAL, error_type TEXT
        );
        INSERT INTO inference_logs VALUES (
            'legacy-req-1', '2026-01-01T00:00:00Z', 'base-qwen3-0.6b', NULL, 'v1', 'v1',
            'cuda:0', 'success', 420.0, 40, 20, 47.6, 1200.0, 5000.0, NULL
        );
        CREATE TABLE model_switch_events (
            event_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, from_model_id TEXT,
            to_model_id TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL DEFAULT ''
        );
        """
    )
    conn.commit()
    conn.close()

    # Opening ExperienceStore / ModelRegistry / ModelMonitor applies v2 non-destructively
    registry = ModelRegistry(db_path=db_path, project_root=tmp_path)
    monitor = ModelMonitor(db_path=db_path, registry=registry)

    base = registry.get_model("base-qwen3-0.6b")
    assert base is not None
    assert base.active_status is True
    assert base.runtime_backend == "transformers"
    assert base.notes == "legacy row"

    logs = monitor.list_inference_logs()
    assert len(logs) == 1
    assert logs[0].request_id == "legacy-req-1"
    assert logs[0].runtime_backend == "transformers"


def test_app_config_has_only_qwen35_as_sole_primary_model_and_no_fallback() -> None:
    import sys
    from PySide6.QtWidgets import QApplication
    from desktop.main import load_app_config
    from desktop.ui.chat_panel import ChatPanel

    _app = QApplication.instance() or QApplication(sys.argv[:1])
    cfg = load_app_config()
    reg_cfg = cfg["model_registry"]
    registered = reg_cfg["registered_models"]

    assert reg_cfg["default_active_model_id"] == "qwen35-4b-q4-k-m"
    assert reg_cfg["fallback_model_id"] is None
    assert len(registered) == 1
    by_id = {m["model_id"]: m for m in registered}
    assert "qwen35-4b-q4-k-m" in by_id
    assert "qwen35-2b-q4-k-m" not in by_id
    assert by_id["qwen35-4b-q4-k-m"]["runtime_backend"] == "llama.cpp"
    assert by_id["qwen35-4b-q4-k-m"]["status"] == "stable"
    assert by_id["qwen35-4b-q4-k-m"]["context_length"] == 4096
    assert all(m["runtime_backend"] == "llama.cpp" for m in registered)

    cfg_text = json.dumps(cfg).lower()
    for legacy_token in (
        "qwen3-0.6b",
        "qwen35-2b",
        "qwen3.5-2b",
        "m1-bootstrap-lora",
        "m2a-naive-lora",
        "m2b-replay-lora",
        "hf_cache_dir",
    ):
        assert legacy_token not in cfg_text

    panel = ChatPanel()
    assert "Qwen3.5-4B" in panel._footer_meta.text()
    assert "0.6B" not in panel._footer_meta.text()
    assert "Qwen3.5-2B" not in panel._footer_meta.text()
    panel.set_model_loaded(True)
    assert "Qwen3.5-4B" in panel._footer_meta.text()
    assert "0.6B" not in panel._footer_meta.text()
    assert "Qwen3.5-2B" not in panel._footer_meta.text()
    panel.set_model_loaded(False)
    assert "Qwen3.5-4B" in panel._footer_meta.text()
    assert "0.6B" not in panel._footer_meta.text()
    assert "Qwen3.5-2B" not in panel._footer_meta.text()
    panel.close()


def test_registry_prune_unlisted_removes_legacy_models_and_preserves_personal_data(
    tmp_path: Path,
) -> None:
    from continual_learning.experience_store import ExperienceStore
    from continual_learning.feedback_collector import FeedbackCollector
    from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
    from continual_learning.memory.memory_policy import MemoryPolicy
    from desktop.main import load_app_config

    db_path = tmp_path / "migration_cleanup.db"
    store = ExperienceStore(db_path=db_path)
    collector = FeedbackCollector(store=store)
    registry = ModelRegistry(db_path=db_path, project_root=tmp_path)
    monitor = ModelMonitor(db_path=db_path, registry=registry)
    mem_mgr = MemoryManager(db_path=db_path, policy=MemoryPolicy(min_confidence=0.65))

    # Seed personal memory, explicit feedback, historical inference log, and legacy models
    mem_mgr.save_candidate(
        MemoryCandidate(
            category="profile",
            memory_key="profile.name",
            memory_value="Aris",
            confidence=0.95,
            source_utterance="Kenalin aku Aris",
        )
    )
    collector.record_helpful(
        user_message="Aku lelah hari ini",
        assistant_response="Terima kasih sudah bercerita.",
        model_id="base-qwen3-0.6b",
    )
    monitor.log_inference(
        model_id="base-qwen3-0.6b",
        device="cuda:0",
        inference_status="success",
        latency_ms=350.0,
        input_tokens=30,
        output_tokens=20,
        runtime_backend="transformers",
    )
    for legacy_id in (
        "base-qwen3-0.6b",
        "m1-bootstrap-lora",
        "m2a-naive-lora",
        "m2b-replay-lora",
        "qwen35-2b-q4-k-m",
    ):
        registry.register_model(
            model_id=legacy_id,
            display_name=legacy_id,
            base_model="Qwen/Qwen3.5-2B" if "35-2b" in legacy_id else "Qwen/Qwen3-0.6B",
            runtime_backend="llama.cpp" if "35-2b" in legacy_id else "transformers",
            set_active=(legacy_id == "base-qwen3-0.6b"),
        )

    cfg = load_app_config()
    models = registry.sync_from_config(cfg, prune_unlisted=True)
    model_ids = [m.model_id for m in models]
    assert model_ids == ["qwen35-4b-q4-k-m"]
    assert all("0.6b" not in mid and "lora" not in mid and "2b" not in mid for mid in model_ids)
    active = registry.get_active_model()
    assert active is not None and active.model_id == "qwen35-4b-q4-k-m"
    assert active.status == "stable" and active.active_status is True
    assert registry.get_fallback_model(cfg) is None

    # All personal memories, explicit feedback, and historical logs MUST remain intact
    memories = mem_mgr.list_memories()
    assert len(memories) == 1 and memories[0].memory_value == "Aris"
    assert len(store.list_feedback()) == 1
    assert len(monitor.list_inference_logs()) == 1


def test_single_model_llama_cpp_switch_failure_does_not_fallback_to_transformers(
    tmp_path: Path,
) -> None:
    mgr = LlamaServerManager(
        LlamaServerConfig(
            binary_path=str(tmp_path / "missing-llama-server.exe"),
            model_path=str(tmp_path / "missing.gguf"),
        ),
        project_root=tmp_path,
        port_probe=lambda _h, _p: False,
    )
    llama = LlamaCppBackend(
        server_manager=mgr,
        model_path=str(tmp_path / "missing.gguf"),
        memory_probe=_healthy_snapshot,
    )
    loader = ModelLoader(hf_cache_dir=str(tmp_path / "hf"), torch_module=_FakeTorch())
    engine = InferenceEngine(
        model_loader=loader,
        llama_backend=llama,
        active_backend_name="llama.cpp",
        fallback_version=None,
    )
    target = ModelVersion(
        model_id="qwen35-4b-q4-k-m",
        display_name="Qwen3.5-4B Q4_K_M",
        base_model="Qwen/Qwen3.5-4B",
        base_model_revision=None,
        adapter_path=None,
        adapter_sha256=None,
        training_stage="base",
        parent_model_id=None,
        registration_timestamp="2026-12-12T00:00:00Z",
        evaluation_report_path=None,
        active_status=True,
        notes="",
        runtime_backend="llama.cpp",
        quantization="Q4_K_M",
        model_path=str(tmp_path / "missing.gguf"),
    )

    sw = engine.switch_model(target_version=target, fallback_version=None, load_now=True)
    assert sw.success is False
    assert sw.fell_back is False
    assert sw.loaded_now is False
    assert engine.active_backend_name == "llama.cpp"
    assert sw.active_model_id == "qwen35-4b-q4-k-m"
