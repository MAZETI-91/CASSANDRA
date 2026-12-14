"""Pluggable local inference backends for CASSANDRA (Transformers & llama.cpp)."""

from core.backends.base_backend import (
    BackendGenerateRequest,
    BackendGenerateResponse,
    InferenceBackend,
    ToolCall,
)
from core.backends.llama_cpp_backend import LlamaCppBackend
from core.backends.transformers_backend import TransformersBackend

__all__ = [
    "BackendGenerateRequest",
    "BackendGenerateResponse",
    "InferenceBackend",
    "LlamaCppBackend",
    "ToolCall",
    "TransformersBackend",
]
