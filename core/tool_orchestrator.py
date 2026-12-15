"""Policy-gated Python tool execution orchestrator for CASSANDRA.

Implements a strict, bounded tool-calling loop:
  model proposes tool -> policy validates allowlist & JSON arguments ->
  Python executes safe local tool -> tool result appended as ``role="tool"``
  message -> model synthesizes final answer.

Hard safety invariants:
- Tool calls are NEVER executed blindly from raw text.
- Malformed JSON arguments or schema violations are cleanly rejected.
- Unregistered / non-allowlisted tools are rejected.
- Parallel tool calls are disabled by default (first call only).
- Execution is strictly capped at ``MAX_TOOL_ROUNDS = 3`` rounds per request.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from core.backends.base_backend import (
    BackendGenerateRequest,
    BackendGenerateResponse,
    InferenceBackend,
    ToolCall,
)

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS: int = 3
DEFAULT_MAX_TOOL_RESULT_CHARS: int = 2800


def _bound_tool_payload(raw_result: Any, *, max_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS) -> str:
    """Serialize a tool result and compact oversized lists/strings to protect 4096-token contexts."""
    if isinstance(raw_result, str):
        serialized = raw_result
    else:
        serialized = json.dumps(raw_result, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return serialized

    if isinstance(raw_result, dict):
        compact = dict(raw_result)
        for list_key in ("results", "pages", "items"):
            entries = compact.get(list_key)
            if not isinstance(entries, list):
                continue
            trimmed_entries: list[Any] = []
            for item in entries[:4]:
                if isinstance(item, dict):
                    c_item = dict(item)
                    for txt_key in ("text", "snippet", "content", "summary"):
                        if isinstance(c_item.get(txt_key), str) and len(c_item[txt_key]) > 320:
                            c_item[txt_key] = c_item[txt_key][:320].rstrip() + "..."
                    hl = c_item.get("highlights")
                    if isinstance(hl, list):
                        c_item["highlights"] = [
                            (str(h)[:220].rstrip() + "...") if len(str(h)) > 220 else str(h)
                            for h in hl[:2]
                        ]
                    trimmed_entries.append(c_item)
                else:
                    trimmed_entries.append(item)
            compact[list_key] = trimmed_entries
        compact["payload_compacted"] = True
        serialized = json.dumps(compact, ensure_ascii=False)
        if len(serialized) <= max_chars:
            return serialized

        # Secondary tightening if still over budget
        for list_key in ("results", "pages", "items"):
            entries = compact.get(list_key)
            if isinstance(entries, list) and len(entries) > 2:
                compact[list_key] = entries[:2]
        serialized = json.dumps(compact, ensure_ascii=False)
        if len(serialized) <= max_chars:
            return serialized

    return serialized[: max(256, max_chars - 32)].rstrip() + "... [truncated]"

_JSON_TYPE_VALIDATORS: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


@dataclass(frozen=True)
class ToolDefinition:
    """Registered local tool definition and Python handler."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    read_only: bool = True

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


@dataclass(frozen=True)
class ToolExecutionTrace:
    """Metadata-only trace of one tool call attempt (never contains raw user text)."""

    round_index: int
    tool_name: str
    status: str  # 'executed', 'rejected_policy', 'rejected_malformed', 'execution_error'
    duration_ms: float
    reason: Optional[str] = None


@dataclass(frozen=True)
class ToolOrchestrationResult:
    """Aggregated result of a single user turn through the tool orchestrator."""

    response: BackendGenerateResponse
    tool_rounds: int = 0
    traces: tuple[ToolExecutionTrace, ...] = ()


class ToolPolicy:
    """Validates tool allowlist membership, JSON arguments, and round limits."""

    def __init__(
        self,
        *,
        allowed_tool_names: Optional[Sequence[str]] = None,
        max_rounds: int = MAX_TOOL_ROUNDS,
        allow_parallel_tool_calls: bool = False,
    ) -> None:
        self._allowed = (
            frozenset(str(n).strip() for n in allowed_tool_names if str(n).strip())
            if allowed_tool_names is not None
            else None
        )
        self._max_rounds = min(MAX_TOOL_ROUNDS, max(1, int(max_rounds)))
        self._allow_parallel = bool(allow_parallel_tool_calls)

    @property
    def max_rounds(self) -> int:
        return self._max_rounds

    @property
    def allow_parallel_tool_calls(self) -> bool:
        return self._allow_parallel

    def is_tool_allowed(self, tool_name: str) -> bool:
        clean = (tool_name or "").strip()
        if not clean:
            return False
        if self._allowed is not None and clean not in self._allowed:
            return False
        return True

    def validate_call(
        self,
        tool_call: ToolCall,
        registry: dict[str, ToolDefinition],
    ) -> tuple[bool, str, str]:
        """Validate a proposed tool call against allowlist and parameter schema.

        Returns ``(ok, status_code, reason)``.
        """
        name = (tool_call.name or "").strip()
        if not name or name not in registry or not self.is_tool_allowed(name):
            return False, "rejected_policy", f"Tool '{name}' is not allowlisted."

        if not tool_call.is_valid_json or tool_call.arguments is None:
            return (
                False,
                "rejected_malformed",
                f"Malformed JSON arguments for tool '{name}': {tool_call.parse_error or 'invalid object'}",
            )

        schema = registry[name].parameters_schema or {}
        args = tool_call.arguments

        required = schema.get("required") or []
        for req_key in required:
            if req_key not in args:
                return (
                    False,
                    "rejected_malformed",
                    f"Missing required argument '{req_key}' for tool '{name}'.",
                )

        properties = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra_keys = set(args.keys()) - set(properties.keys())
            if extra_keys:
                return (
                    False,
                    "rejected_malformed",
                    f"Unexpected arguments {sorted(extra_keys)} for tool '{name}'.",
                )

        for key, value in args.items():
            prop_schema = properties.get(key)
            if not isinstance(prop_schema, dict):
                continue
            expected_type = prop_schema.get("type")
            if isinstance(expected_type, str) and expected_type in _JSON_TYPE_VALIDATORS:
                allowed_py_types = _JSON_TYPE_VALIDATORS[expected_type]
                # Guard against bool being a subclass of int in Python
                if expected_type in ("integer", "number") and isinstance(value, bool):
                    return (
                        False,
                        "rejected_malformed",
                        f"Argument '{key}' must be {expected_type}, got boolean.",
                    )
                if not isinstance(value, allowed_py_types):
                    return (
                        False,
                        "rejected_malformed",
                        f"Argument '{key}' must be {expected_type}, got {type(value).__name__}.",
                    )

            # Enforce enum constraints when declared
            allowed_enum = prop_schema.get("enum")
            if isinstance(allowed_enum, list) and value not in allowed_enum:
                return (
                    False,
                    "rejected_malformed",
                    f"Argument '{key}' must be one of {allowed_enum}, got {value!r}.",
                )

            # Enforce numeric bounds when declared
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                min_val = prop_schema.get("minimum")
                max_val = prop_schema.get("maximum")
                if min_val is not None and value < min_val:
                    return (
                        False,
                        "rejected_malformed",
                        f"Argument '{key}' must be >= {min_val}, got {value}.",
                    )
                if max_val is not None and value > max_val:
                    return (
                        False,
                        "rejected_malformed",
                        f"Argument '{key}' must be <= {max_val}, got {value}.",
                    )

            # Enforce array bounds and element types when declared
            if isinstance(value, list):
                min_items = prop_schema.get("minItems")
                max_items = prop_schema.get("maxItems")
                if min_items is not None and len(value) < int(min_items):
                    return (
                        False,
                        "rejected_malformed",
                        f"Argument '{key}' requires at least {min_items} item(s).",
                    )
                if max_items is not None and len(value) > int(max_items):
                    return (
                        False,
                        "rejected_malformed",
                        f"Argument '{key}' allows at most {max_items} item(s), got {len(value)}.",
                    )
                items_schema = prop_schema.get("items")
                if isinstance(items_schema, dict):
                    item_type = items_schema.get("type")
                    if isinstance(item_type, str) and item_type in _JSON_TYPE_VALIDATORS:
                        item_py_types = _JSON_TYPE_VALIDATORS[item_type]
                        for idx, elem in enumerate(value):
                            if item_type in ("integer", "number") and isinstance(elem, bool):
                                return (
                                    False,
                                    "rejected_malformed",
                                    f"Argument '{key}[{idx}]' must be {item_type}, got boolean.",
                                )
                            if not isinstance(elem, item_py_types):
                                return (
                                    False,
                                    "rejected_malformed",
                                    f"Argument '{key}[{idx}]' must be {item_type}, got {type(elem).__name__}.",
                                )

        return True, "ok", ""


class ToolOrchestrator:
    """Runs policy-gated multi-round tool calls with a strict round cap (<= 3)."""

    def __init__(
        self,
        tools: Optional[Sequence[ToolDefinition]] = None,
        policy: Optional[ToolPolicy] = None,
    ) -> None:
        self._registry: dict[str, ToolDefinition] = {}
        for tool in tools or ():
            self.register_tool(tool)
        self._policy = policy or ToolPolicy(max_rounds=MAX_TOOL_ROUNDS)
        self._turn_reset_hooks: list[Callable[[], None]] = []

    def add_turn_reset_hook(self, hook: Callable[[], None]) -> None:
        self._turn_reset_hooks.append(hook)

    @property
    def policy(self) -> ToolPolicy:
        return self._policy

    def register_tool(self, tool: ToolDefinition) -> None:
        clean_name = (tool.name or "").strip()
        if not clean_name:
            raise ValueError("Tool name must not be empty.")
        self._registry[clean_name] = tool

    def list_allowed_openai_tools(self) -> list[dict[str, Any]]:
        return [
            tool.to_openai_tool()
            for name, tool in self._registry.items()
            if self._policy.is_tool_allowed(name)
        ]

    def run(
        self,
        backend: InferenceBackend,
        request: BackendGenerateRequest,
        *,
        enable_tools: bool = True,
    ) -> ToolOrchestrationResult:
        """Execute up to ``policy.max_rounds`` (<= 3) policy-gated tool rounds."""
        for hook in self._turn_reset_hooks:
            try:
                hook()
            except Exception:
                pass
        openai_tools = self.list_allowed_openai_tools() if enable_tools else []
        working_messages: list[dict[str, Any]] = [dict(m) for m in request.messages]

        total_prompt_tokens = 0
        total_generated_tokens = 0
        total_latency_ms = 0.0
        peak_vram_mb: Optional[float] = None
        traces: list[ToolExecutionTrace] = []

        def _invoke(tools_payload: Optional[list[dict[str, Any]]]) -> BackendGenerateResponse:
            sub_req = BackendGenerateRequest(
                messages=working_messages,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                repetition_penalty=request.repetition_penalty,
                presence_penalty=request.presence_penalty,
                do_sample=request.do_sample,
                tools=tools_payload if tools_payload else None,
                parallel_tool_calls=self._policy.allow_parallel_tool_calls,
                enable_thinking=request.enable_thinking,
                cancel_event=request.cancel_event,
                timeout_s=request.timeout_s,
                formatted_text=None if tools_payload else request.formatted_text,
                thinking_disabled=request.thinking_disabled,
            )
            return backend.generate(sub_req)

        def _accumulate(resp: BackendGenerateResponse) -> None:
            nonlocal total_prompt_tokens, total_generated_tokens, total_latency_ms, peak_vram_mb
            total_prompt_tokens += int(resp.prompt_tokens)
            total_generated_tokens += int(resp.generated_tokens)
            total_latency_ms += float(resp.latency_ms)
            if resp.peak_vram_mb is not None:
                peak_vram_mb = (
                    resp.peak_vram_mb
                    if peak_vram_mb is None
                    else max(peak_vram_mb, resp.peak_vram_mb)
                )

        # Initial call
        response = _invoke(openai_tools if openai_tools else None)
        _accumulate(response)

        rounds_executed = 0
        while response.tool_calls and openai_tools and rounds_executed < self._policy.max_rounds:
            rounds_executed += 1
            calls_to_process = (
                response.tool_calls
                if self._policy.allow_parallel_tool_calls
                else response.tool_calls[:1]
            )

            assistant_tool_calls_payload = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_raw,
                    },
                }
                for tc in calls_to_process
            ]
            working_messages.append(
                {
                    "role": "assistant",
                    "content": response.content or "",
                    "tool_calls": assistant_tool_calls_payload,
                }
            )

            for tc in calls_to_process:
                t0 = time.perf_counter()
                ok, status_code, reason = self._policy.validate_call(tc, self._registry)
                if not ok:
                    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    traces.append(
                        ToolExecutionTrace(
                            round_index=rounds_executed,
                            tool_name=tc.name or "unknown",
                            status=status_code,
                            duration_ms=dur_ms,
                            reason=reason,
                        )
                    )
                    logger.info(
                        "Tool call blocked by policy | round=%d tool=%s status=%s",
                        rounds_executed,
                        tc.name or "unknown",
                        status_code,
                    )
                    tool_payload = json.dumps(
                        {"ok": False, "error": status_code, "message": reason},
                        ensure_ascii=False,
                    )
                else:
                    tool_def = self._registry[tc.name]
                    try:
                        raw_result = tool_def.handler(dict(tc.arguments or {}))
                        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        traces.append(
                            ToolExecutionTrace(
                                round_index=rounds_executed,
                                tool_name=tc.name,
                                status="executed",
                                duration_ms=dur_ms,
                            )
                        )
                        logger.info(
                            "Tool call executed | round=%d tool=%s duration=%.1f ms",
                            rounds_executed,
                            tc.name,
                            dur_ms,
                        )
                        tool_payload = _bound_tool_payload(raw_result)
                    except Exception as exc:
                        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        traces.append(
                            ToolExecutionTrace(
                                round_index=rounds_executed,
                                tool_name=tc.name,
                                status="execution_error",
                                duration_ms=dur_ms,
                                reason=type(exc).__name__,
                            )
                        )
                        logger.warning(
                            "Tool execution failed safely | round=%d tool=%s err=%s",
                            rounds_executed,
                            tc.name,
                            type(exc).__name__,
                        )
                        tool_payload = json.dumps(
                            {
                                "ok": False,
                                "error": "execution_error",
                                "message": f"Tool execution error ({type(exc).__name__}).",
                            },
                            ensure_ascii=False,
                        )

                working_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": tool_payload,
                    }
                )

            # On final allowed round, disable further tool proposals to force synthesis
            next_tools = openai_tools if rounds_executed < self._policy.max_rounds else None
            response = _invoke(next_tools)
            _accumulate(response)

        tps = (
            round(total_generated_tokens / (total_latency_ms / 1000.0), 2)
            if total_generated_tokens > 0 and total_latency_ms > 0
            else response.tokens_per_second
        )
        final_response = BackendGenerateResponse(
            content=response.content,
            reasoning_content=response.reasoning_content,
            tool_calls=(),
            finish_reason=response.finish_reason,
            prompt_tokens=total_prompt_tokens,
            generated_tokens=total_generated_tokens,
            latency_ms=round(total_latency_ms, 2),
            tokens_per_second=tps,
            peak_vram_mb=peak_vram_mb,
            device=response.device,
            dtype=response.dtype,
            runtime_backend=response.runtime_backend,
            runtime_version=response.runtime_version,
            model_sha256=response.model_sha256,
            thinking_disabled=response.thinking_disabled,
            timings=response.timings,
        )
        return ToolOrchestrationResult(
            response=final_response,
            tool_rounds=rounds_executed,
            traces=tuple(traces),
        )
