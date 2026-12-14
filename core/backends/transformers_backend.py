"""Thin InferenceBackend adapter wrapping CASSANDRA's existing Transformers ModelLoader.

Preserves 100% of Milestone 2/4/4.1 behavior, CUDA OOM handling, memory guards,
and mock test compatibility without modifying PyTorch/Transformers dependencies.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import nullcontext
from typing import Any, Optional

from core.backends.base_backend import (
    BackendGenerateRequest,
    BackendGenerateResponse,
)
from core.model_loader import (
    ModelLoader,
    _is_cuda_oom_exception,
)
from core.prompt_manager import PromptManager

logger = logging.getLogger(__name__)


class TransformersBackend:
    """Thin adapter exposing ModelLoader through the InferenceBackend protocol."""

    def __init__(self, model_loader: ModelLoader) -> None:
        self._loader = model_loader

    @property
    def model_loader(self) -> ModelLoader:
        return self._loader

    @property
    def backend_name(self) -> str:
        return "transformers"

    @property
    def is_loaded(self) -> bool:
        return self._loader.is_loaded

    @property
    def active_model_id(self) -> str:
        return self._loader.active_model_id

    @property
    def device(self) -> str:
        return self._loader.device

    @property
    def dtype_name(self) -> str:
        return self._loader.dtype_name

    @property
    def runtime_version(self) -> Optional[str]:
        tf_mod = sys.modules.get("transformers")
        torch_mod = getattr(self._loader, "_injected_torch", None) or sys.modules.get("torch")
        parts: list[str] = []
        if tf_mod is not None and getattr(tf_mod, "__version__", None):
            parts.append(f"transformers={tf_mod.__version__}")
        if torch_mod is not None and getattr(torch_mod, "__version__", None):
            parts.append(f"torch={torch_mod.__version__}")
        return ", ".join(parts) if parts else "transformers"

    @property
    def model_sha256(self) -> Optional[str]:
        return None

    @property
    def adapter_sha256(self) -> Optional[str]:
        return self._loader.adapter_sha256

    def load(self) -> tuple[Any, Any]:
        return self._loader.load()

    def unload(self) -> Any:
        return self._loader.unload()

    def health_check(self) -> tuple[bool, str]:
        if self._loader.is_loaded:
            return True, f"Transformers ready ({self._loader.active_model_id} on {self._loader.device})"
        return False, f"Transformers {self._loader.state.value}"

    def status_summary(self) -> dict[str, Any]:
        summary = dict(self._loader.status_summary())
        summary["runtime_backend"] = self.backend_name
        summary["runtime_version"] = self.runtime_version
        summary["model_sha256"] = self.model_sha256
        return summary

    def generate(self, request: BackendGenerateRequest) -> BackendGenerateResponse:
        """Run local PyTorch/Transformers generation using the loaded ModelLoader."""
        model, tokenizer = self._loader.load()
        torch_module = self._loader._get_torch()

        formatted_text = request.formatted_text
        thinking_disabled = request.thinking_disabled
        if not formatted_text:
            formatted_text, thinking_disabled = PromptManager._apply_chat_template(
                [
                    {
                        "role": str(m.get("role", "user")),
                        "content": str(m.get("content", "")),
                    }
                    for m in request.messages
                ],
                tokenizer,
            )

        encoded: Any = None
        input_ids: Any = None
        output_ids: Any = None
        new_tokens: Any = None

        try:
            cuda_available = (
                hasattr(torch_module, "cuda") and torch_module.cuda.is_available()
            )
            effective_device = self._loader.device if cuda_available else "cpu"
            if cuda_available and hasattr(torch_module.cuda, "reset_peak_memory_stats"):
                torch_module.cuda.reset_peak_memory_stats()

            encoded = tokenizer(
                formatted_text,
                return_tensors="pt",
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"]
            if hasattr(input_ids, "to"):
                encoded = {
                    k: v.to(self._loader.device) if hasattr(v, "to") else v
                    for k, v in encoded.items()
                }
                input_ids = encoded["input_ids"]

            prompt_token_count = int(input_ids.shape[-1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max(16, int(request.max_new_tokens)),
                "do_sample": bool(request.do_sample),
                "repetition_penalty": float(request.repetition_penalty),
            }
            if request.do_sample:
                gen_kwargs["temperature"] = float(request.temperature)
                gen_kwargs["top_p"] = float(request.top_p)
                gen_kwargs["top_k"] = int(request.top_k)

            pad_id = getattr(tokenizer, "pad_token_id", None)
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if pad_id is None and eos_id is not None:
                pad_id = eos_id
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = pad_id
            if eos_id is not None:
                gen_kwargs["eos_token_id"] = eos_id

            ctx = (
                torch_module.inference_mode()
                if hasattr(torch_module, "inference_mode")
                else nullcontext()
            )
            gen_start = time.perf_counter()
            with ctx:
                output_ids = model.generate(**encoded, **gen_kwargs)
            if cuda_available and hasattr(torch_module.cuda, "synchronize"):
                torch_module.cuda.synchronize()
            gen_elapsed_ms = (time.perf_counter() - gen_start) * 1000.0

            new_tokens = output_ids[0][prompt_token_count:]
            generated_token_count = int(len(new_tokens))
            tps = (
                round(generated_token_count / (gen_elapsed_ms / 1000.0), 2)
                if generated_token_count > 0 and gen_elapsed_ms > 0
                else None
            )

            raw_text = str(
                tokenizer.decode(
                    new_tokens,
                    skip_special_tokens=True,
                )
            )
            cleaned_content = PromptManager.strip_residual_think_tags(raw_text)

            peak_vram_mb: Optional[float] = None
            if cuda_available and hasattr(torch_module.cuda, "max_memory_allocated"):
                peak_vram_mb = round(
                    torch_module.cuda.max_memory_allocated() / (1024**2), 2
                )

            return BackendGenerateResponse(
                content=cleaned_content,
                reasoning_content=None,
                tool_calls=(),
                finish_reason="stop",
                prompt_tokens=prompt_token_count,
                generated_tokens=generated_token_count,
                latency_ms=round(gen_elapsed_ms, 2),
                tokens_per_second=tps,
                peak_vram_mb=peak_vram_mb,
                device=effective_device,
                dtype=self._loader.dtype_name,
                runtime_backend=self.backend_name,
                runtime_version=self.runtime_version,
                model_sha256=None,
                thinking_disabled=thinking_disabled,
            )
        except Exception as exc:
            if _is_cuda_oom_exception(exc, torch_module):
                try:
                    if (
                        hasattr(torch_module, "cuda")
                        and torch_module.cuda.is_available()
                    ):
                        torch_module.cuda.empty_cache()
                except Exception:
                    pass
            raise
        finally:
            del new_tokens
            del output_ids
            del input_ids
            del encoded
