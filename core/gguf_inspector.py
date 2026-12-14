"""Zero-dependency GGUF binary header metadata reader and SHA-256 verifier.

Reads only the GGUF header metadata key-value section without loading model
tensors into RAM so CASSANDRA can verify model architecture (e.g. ``qwen35``),
layer count, context length, and embedded chat templates before starting
``llama-server.exe``.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional

_GGUF_MAGIC = b"GGUF"

# GGUF metadata value types (spec v2/v3)
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<?", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}


class GGUFInspectError(RuntimeError):
    """Raised when a GGUF file is missing, truncated, or malformed."""


@dataclass(frozen=True)
class GGUFMetadata:
    """Structured summary of GGUF header metadata."""

    path: Path
    file_size_bytes: int
    version: int
    tensor_count: int
    kv_count: int
    architecture: Optional[str]
    model_name: Optional[str]
    file_type: Optional[int]
    quantization_version: Optional[int]
    context_length: Optional[int]
    block_count: Optional[int]
    has_chat_template: bool
    chat_template: Optional[str]
    sha256: Optional[str] = None
    kv_summary: dict[str, Any] = None  # type: ignore[assignment]


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFInspectError(f"Unexpected EOF while reading GGUF header (wanted {n} bytes, got {len(data)}).")
    return data


def _read_string(fh: BinaryIO, *, max_keep_bytes: int = 262144) -> str:
    length = struct.unpack("<Q", _read_exact(fh, 8))[0]
    if length > 64 * 1024 * 1024:
        raise GGUFInspectError(f"Implausible GGUF string length: {length}")
    if length <= max_keep_bytes:
        raw = _read_exact(fh, length)
        return raw.decode("utf-8", errors="replace")
    fh.seek(length, 1)
    return f"<skipped:{length}B>"


def _skip_or_read_value(fh: BinaryIO, val_type: int, *, keep_value: bool) -> Any:
    if val_type in _SCALAR_STRUCTS:
        fmt, size = _SCALAR_STRUCTS[val_type]
        raw = _read_exact(fh, size)
        return struct.unpack(fmt, raw)[0] if keep_value else None

    if val_type == _GGUF_TYPE_STRING:
        if keep_value:
            return _read_string(fh)
        length = struct.unpack("<Q", _read_exact(fh, 8))[0]
        if length > 64 * 1024 * 1024:
            raise GGUFInspectError(f"Implausible GGUF string length: {length}")
        fh.seek(length, 1)
        return None

    if val_type == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > 10_000_000:
            raise GGUFInspectError(f"Implausible GGUF array length: {count}")
        if elem_type in _SCALAR_STRUCTS and not keep_value:
            _, size = _SCALAR_STRUCTS[elem_type]
            fh.seek(size * count, 1)
            return None
        items = []
        for _ in range(count):
            v = _skip_or_read_value(fh, elem_type, keep_value=keep_value and count <= 64)
            if keep_value and count <= 64:
                items.append(v)
        return items if (keep_value and count <= 64) else f"<array:{count}>"

    raise GGUFInspectError(f"Unknown GGUF metadata value type: {val_type}")


def compute_file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 of a local file in 1 MiB streaming chunks."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def inspect_gguf_metadata(
    path: Path | str,
    *,
    compute_sha256: bool = False,
) -> GGUFMetadata:
    """Inspect GGUF binary header metadata without loading model tensors."""
    file_path = Path(path)
    if not file_path.is_file():
        raise GGUFInspectError(f"GGUF file not found: {file_path}")

    file_size = file_path.stat().st_size
    kept_kvs: dict[str, Any] = {}
    interesting_prefixes = (
        "general.",
        "tokenizer.chat_template",
        "tokenizer.ggml.model",
    )
    interesting_suffixes = (
        ".context_length",
        ".block_count",
        ".embedding_length",
        ".attention.head_count",
        ".attention.head_count_kv",
        ".full_attention_interval",
        ".ssm.",
    )

    with file_path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != _GGUF_MAGIC:
            raise GGUFInspectError(
                f"Invalid GGUF magic header in {file_path.name}: {magic!r}"
            )
        version = struct.unpack("<I", _read_exact(fh, 4))[0]
        if version not in (2, 3):
            raise GGUFInspectError(f"Unsupported GGUF version: {version}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))

        for _ in range(kv_count):
            key = _read_string(fh, max_keep_bytes=4096)
            val_type = struct.unpack("<I", _read_exact(fh, 4))[0]
            keep = key.startswith(interesting_prefixes) or any(
                key.endswith(suf) or suf in key for suf in interesting_suffixes
            )
            value = _skip_or_read_value(fh, val_type, keep_value=keep)
            if keep and value is not None:
                kept_kvs[key] = value

    arch = str(kept_kvs["general.architecture"]) if "general.architecture" in kept_kvs else None
    model_name = str(kept_kvs["general.name"]) if "general.name" in kept_kvs else None
    file_type = int(kept_kvs["general.file_type"]) if "general.file_type" in kept_kvs else None
    quant_ver = (
        int(kept_kvs["general.quantization_version"])
        if "general.quantization_version" in kept_kvs
        else None
    )

    ctx_len: Optional[int] = None
    block_count: Optional[int] = None
    if arch:
        if f"{arch}.context_length" in kept_kvs:
            ctx_len = int(kept_kvs[f"{arch}.context_length"])
        if f"{arch}.block_count" in kept_kvs:
            block_count = int(kept_kvs[f"{arch}.block_count"])

    chat_tpl_raw = kept_kvs.get("tokenizer.chat_template")
    chat_tpl = str(chat_tpl_raw) if isinstance(chat_tpl_raw, str) and chat_tpl_raw.strip() else None

    digest = compute_file_sha256(file_path) if compute_sha256 else None
    return GGUFMetadata(
        path=file_path,
        file_size_bytes=file_size,
        version=version,
        tensor_count=int(tensor_count),
        kv_count=int(kv_count),
        architecture=arch,
        model_name=model_name,
        file_type=file_type,
        quantization_version=quant_ver,
        context_length=ctx_len,
        block_count=block_count,
        has_chat_template=bool(chat_tpl),
        chat_template=chat_tpl,
        sha256=digest,
        kv_summary={k: v for k, v in kept_kvs.items() if k != "tokenizer.chat_template"},
    )
