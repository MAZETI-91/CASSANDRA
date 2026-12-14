"""Configurable Python/Rust native backend bridge for CASSANDRA memory scoring (M5.3).

Supports three explicit backend modes:
- ``python``: Always use the pure-Python reference implementation.
- ``rust``: Require the native PyO3 ``cassandra_memory_core`` extension; raise
  ``RustBackendUnavailableError`` explicitly if it cannot be loaded or fails
  its initialization self-check.
- ``auto`` (default): Load and self-check ``cassandra_memory_core``; use Rust
  when healthy, otherwise fall back to Python while logging and recording the
  exact load/verification error in diagnostics (never silently hidden).
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

logger = logging.getLogger(__name__)

BackendMode = Literal["auto", "rust", "python"]
VALID_BACKEND_MODES: frozenset[str] = frozenset({"auto", "rust", "python"})

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "configs" / "app_config.json"
_IN_TREE_PYTHON_DIR = _PROJECT_ROOT / "rust" / "cassandra_memory_core" / "python"


class RustBackendUnavailableError(RuntimeError):
    """Raised when ``mode='rust'`` is requested but the native extension is unavailable."""


@dataclass(frozen=True)
class RustBackendDiagnostics:
    """Structured diagnostic snapshot for the memory scoring backend."""

    configured_mode: str
    active_backend: str  # "rust" or "python"
    rust_available: bool
    self_check_passed: bool
    module_path: Optional[str]
    load_error: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_mode": self.configured_mode,
            "active_backend": self.active_backend,
            "rust_available": self.rust_available,
            "self_check_passed": self.self_check_passed,
            "module_path": self.module_path,
            "load_error": self.load_error,
        }


def _read_configured_mode_from_app_config(
    config_path: Path = _DEFAULT_CONFIG_PATH,
) -> str:
    env_mode = os.environ.get("CASSANDRA_RUST_MEMORY_BACKEND", "").strip().lower()
    if env_mode:
        return env_mode

    try:
        if config_path.exists():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            mem_cfg = data.get("memory", {})
            if isinstance(mem_cfg, dict):
                raw = str(mem_cfg.get("rust_backend_mode", "auto")).strip().lower()
                if raw:
                    return raw
    except Exception as exc:
        logger.warning("Failed to read memory.rust_backend_mode from %s: %s", config_path, exc)
    return "auto"


def _import_rust_module() -> tuple[Optional[Any], Optional[str], Optional[str]]:
    """Attempt to import ``cassandra_memory_core`` (installed or in-tree)."""
    in_tree_str = str(_IN_TREE_PYTHON_DIR)
    if _IN_TREE_PYTHON_DIR.is_dir() and in_tree_str not in sys.path:
        sys.path.insert(0, in_tree_str)

    try:
        mod = importlib.import_module("cassandra_memory_core")
        mod_path = getattr(mod, "__file__", None)
        return mod, str(mod_path) if mod_path else None, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _run_rust_self_check(mod: Any) -> tuple[bool, Optional[str]]:
    """Run a deterministic initialization self-check on the loaded Rust extension."""
    from continual_learning.memory.lexical_scorer import (
        lexical_overlap_score_fields as py_lexical_overlap_score_fields,
        score_candidates_batch as py_score_candidates_batch,
    )

    try:
        single = mod.lexical_overlap_score_fields(
            ["proyek", "skripsi"],
            "education",
            "education.thesis",
            "Menyusun skripsiku untuk proyek lokal",
        )
        expected_single = py_lexical_overlap_score_fields(
            ["proyek", "skripsi"],
            "education",
            "education.thesis",
            "Menyusun skripsiku untuk proyek lokal",
        )
        if abs(float(single) - float(expected_single)) > 1e-9:
            return (
                False,
                f"Self-check mismatch on lexical_overlap_score_fields: rust={single} != python={expected_single}",
            )

        batch = mod.score_candidates_batch(
            ["proyek"],
            ["project"],
            ["project", "work"],
            ["p.1", "w.1"],
            ["Proyek Rust", "Rapat harian"],
            [0.8, -1.0],
        )
        expected_batch = py_score_candidates_batch(
            ["proyek"],
            ["project"],
            ["project", "work"],
            ["p.1", "w.1"],
            ["Proyek Rust", "Rapat harian"],
            [0.8, -1.0],
        )
        if list(batch) != list(expected_batch):
            return (
                False,
                f"Self-check mismatch on score_candidates_batch: rust={batch} != python={expected_batch}",
            )
        return True, None
    except Exception as exc:
        return False, f"Self-check exception: {type(exc).__name__}: {exc}"


class RustMemoryScoringBackend:
    """Safe, observable dispatcher between native Rust (PyO3) and pure Python."""

    def __init__(
        self,
        mode: Optional[str] = None,
        *,
        rust_module_override: Optional[Any] = None,
        force_rust_import_error: Optional[str] = None,
    ) -> None:
        raw_mode = (mode if mode is not None else _read_configured_mode_from_app_config()).strip().lower()
        if raw_mode not in VALID_BACKEND_MODES:
            raise ValueError(
                f"Invalid rust_backend_mode {raw_mode!r}. Expected one of: 'auto', 'rust', 'python'."
            )

        self._configured_mode: str = raw_mode
        self._rust_mod: Optional[Any] = None
        self._module_path: Optional[str] = None
        self._load_error: Optional[str] = None
        self._self_check_passed: bool = False
        self._active_backend: str = "python"

        if raw_mode == "python":
            logger.info("Memory scoring backend initialized: mode=python, active=python")
            return

        if force_rust_import_error is not None:
            mod, mod_path, err = None, None, force_rust_import_error
        elif rust_module_override is not None:
            mod = rust_module_override
            mod_path = getattr(mod, "__file__", "<override>")
            err = None
        else:
            mod, mod_path, err = _import_rust_module()

        self._module_path = mod_path
        if mod is None:
            self._load_error = err or "Unknown import failure"
            if raw_mode == "rust":
                logger.error(
                    "Memory scoring backend FAILED (mode=rust required): %s",
                    self._load_error,
                )
                raise RustBackendUnavailableError(
                    f"Rust memory backend required (mode='rust') but unavailable: {self._load_error}"
                )
            logger.warning(
                "Memory scoring backend falling back to Python (mode=auto): %s",
                self._load_error,
            )
            return

        ok, check_err = _run_rust_self_check(mod)
        self._self_check_passed = ok
        if not ok:
            self._load_error = check_err or "Self-check failed"
            if raw_mode == "rust":
                logger.error(
                    "Memory scoring backend FAILED self-check (mode=rust): %s",
                    self._load_error,
                )
                raise RustBackendUnavailableError(
                    f"Rust memory backend failed initialization self-check: {self._load_error}"
                )
            logger.warning(
                "Memory scoring backend falling back to Python after self-check failure (mode=auto): %s",
                self._load_error,
            )
            return

        self._rust_mod = mod
        self._active_backend = "rust"
        logger.info(
            "Memory scoring backend initialized: mode=%s, active=rust, module=%s",
            self._configured_mode,
            self._module_path,
        )

    @property
    def configured_mode(self) -> str:
        return self._configured_mode

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def using_rust(self) -> bool:
        return self._active_backend == "rust" and self._rust_mod is not None

    def get_diagnostics(self) -> RustBackendDiagnostics:
        return RustBackendDiagnostics(
            configured_mode=self._configured_mode,
            active_backend=self._active_backend,
            rust_available=self._rust_mod is not None,
            self_check_passed=self._self_check_passed,
            module_path=self._module_path,
            load_error=self._load_error,
        )

    def lexical_overlap_score_fields(
        self,
        query_tokens: Sequence[str],
        category: str,
        memory_key: str,
        memory_value: str,
    ) -> float:
        if self._rust_mod is not None:
            return float(
                self._rust_mod.lexical_overlap_score_fields(
                    list(query_tokens),
                    category,
                    memory_key,
                    memory_value,
                )
            )
        from continual_learning.memory.lexical_scorer import (
            lexical_overlap_score_fields as py_lexical_overlap_score_fields,
        )

        return py_lexical_overlap_score_fields(
            query_tokens,
            category,
            memory_key,
            memory_value,
        )

    def score_candidates_batch(
        self,
        query_tokens: Sequence[str],
        target_categories: Sequence[str],
        categories: Sequence[str],
        memory_keys: Sequence[str],
        memory_values: Sequence[str],
        existing_scores: Sequence[float],
    ) -> list[float]:
        if self._rust_mod is not None:
            return list(
                self._rust_mod.score_candidates_batch(
                    list(query_tokens),
                    list(target_categories),
                    list(categories),
                    list(memory_keys),
                    list(memory_values),
                    [float(s) for s in existing_scores],
                )
            )
        from continual_learning.memory.lexical_scorer import (
            score_candidates_batch as py_score_candidates_batch,
        )

        return py_score_candidates_batch(
            query_tokens,
            target_categories,
            categories,
            memory_keys,
            memory_values,
            existing_scores,
        )


_DEFAULT_BACKEND: Optional[RustMemoryScoringBackend] = None


def get_memory_scoring_backend(
    mode: Optional[str] = None,
    *,
    force_reload: bool = False,
) -> RustMemoryScoringBackend:
    """Return a cached or explicitly configured memory scoring backend instance."""
    global _DEFAULT_BACKEND
    if mode is not None:
        return RustMemoryScoringBackend(mode=mode)
    if _DEFAULT_BACKEND is None or force_reload:
        _DEFAULT_BACKEND = RustMemoryScoringBackend()
    return _DEFAULT_BACKEND


def get_memory_backend_diagnostics() -> dict[str, Any]:
    """Return structured diagnostics for the active default memory scoring backend."""
    return get_memory_scoring_backend().get_diagnostics().to_dict()
