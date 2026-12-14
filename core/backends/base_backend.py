"""Backend protocol and shared request/response types for local inference."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable


class BackendError(RuntimeError):
    """Base error raised by a local inference backend during generation."""


class BackendTimeoutError(BackendError):
    """Raised when a local backend generation request exceeds its timeout."""


class BackendCancelledError(BackendError):
    """Raised when a local backend generation request is cancelled."""


@dataclass(frozen=True)
class ToolCall:
    """Single function/tool call proposed by a chat-completion backend."""

    id: str
    name: str
    arguments_raw: str
    arguments: Optional[dict[str, Any]] = None
    parse_error: Optional[str] = None

    @property
    def is_valid_json(self) -> bool:
        return self.parse_error is None and isinstance(self.arguments, dict)


@dataclass(frozen=True)
class BackendGenerateRequest:
    """Normalized local chat-completion request accepted by any backend."""

    messages: list[dict[str, Any]]
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.08
    presence_penalty: float = 0.0
    do_sample: bool = True
    tools: Optional[list[dict[str, Any]]] = None
    parallel_tool_calls: bool = False
    enable_thinking: bool = False
    cancel_event: Optional[threading.Event] = None
    timeout_s: Optional[float] = None
    formatted_text: Optional[str] = None
    thinking_disabled: bool = True
    seed: Optional[int] = None
    # False makes the server evaluate the whole prompt instead of reusing cached context
    reuse_prompt_cache: bool = True


@dataclass(frozen=True)
class BackendGenerateResponse:
    """Normalized local chat-completion response returned by any backend."""

    content: str
    reasoning_content: Optional[str] = None
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    generated_tokens: int = 0
    latency_ms: float = 0.0
    tokens_per_second: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    device: str = "cuda:0"
    dtype: str = "unknown"
    runtime_backend: str = "transformers"
    runtime_version: Optional[str] = None
    model_sha256: Optional[str] = None
    thinking_disabled: bool = True
    timings: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class InferenceBackend(Protocol):
    """Minimal protocol shared by TransformersBackend and LlamaCppBackend."""

    @property
    def backend_name(self) -> str: ...

    @property
    def is_loaded(self) -> bool: ...

    @property
    def active_model_id(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def dtype_name(self) -> str: ...

    @property
    def runtime_version(self) -> Optional[str]: ...

    @property
    def model_sha256(self) -> Optional[str]: ...

    @property
    def adapter_sha256(self) -> Optional[str]: ...

    def load(self) -> Any: ...

    def unload(self) -> Any: ...

    def generate(self, request: BackendGenerateRequest) -> BackendGenerateResponse: ...

    def health_check(self) -> tuple[bool, str]: ...

    def status_summary(self) -> dict[str, Any]: ...
