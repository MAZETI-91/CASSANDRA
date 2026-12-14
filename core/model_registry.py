"""SQLite-backed Model Registry for CASSANDRA.

Tracks CASSANDRA's primary local GGUF model (``Qwen3.5-4B Q4_K_M`` via
``llama.cpp``) and future compatible LoRA adapter versions inside the local
SQLite database (``data/cassandra.db``), computes deterministic SHA-256 hashes,
enforces adapter-to-base compatibility guards, manages the single active model
flag, audits switch/fallback events, and supports local JSON export.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from continual_learning.experience_store import (
    DEFAULT_DB_PATH,
    ExperienceStore,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MONITORING_EXPORT_DIR = PROJECT_ROOT / "data" / "monitoring"

VALID_SWITCH_STATUSES: frozenset[str] = frozenset({"switched", "fallback", "failed"})
_IGNORED_HASH_FILES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db", ".gitkeep"})


@dataclass(frozen=True)
class ModelVersion:
    """Registered base model, GGUF runtime model, or LoRA adapter metadata."""

    model_id: str
    display_name: str
    base_model: str
    base_model_revision: Optional[str]
    adapter_path: Optional[str]
    adapter_sha256: Optional[str]
    training_stage: str
    parent_model_id: Optional[str]
    registration_timestamp: str
    evaluation_report_path: Optional[str]
    active_status: bool
    notes: str
    runtime_backend: str = "transformers"
    quantization: Optional[str] = None
    model_path: Optional[str] = None
    model_sha256: Optional[str] = None
    context_length: Optional[int] = None
    runtime_version: Optional[str] = None
    status: str = "stable"


@dataclass(frozen=True)
class ModelSwitchEvent:
    """Audit record of a model switch, fallback, or switch failure."""

    event_id: str
    timestamp: str
    from_model_id: Optional[str]
    to_model_id: str
    status: str
    reason: str


def resolve_local_path(
    raw_path: Optional[str | Path],
    project_root: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve an optional relative path against project_root cleanly."""
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    p = Path(text)
    if p.is_absolute():
        return p
    root = project_root or PROJECT_ROOT
    return root / p


def compute_adapter_sha256(
    adapter_path: Optional[str | Path],
    project_root: Optional[Path] = None,
) -> Optional[str]:
    """Compute a deterministic SHA-256 fingerprint for a local adapter file/dir.

    Returns ``None`` if no adapter path is configured or the path does not exist yet.
    """
    resolved = resolve_local_path(adapter_path, project_root=project_root)
    if resolved is None or not resolved.exists():
        return None

    hasher = hashlib.sha256()
    if resolved.is_file():
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    if resolved.is_dir():
        files = sorted(
            p
            for p in resolved.rglob("*")
            if p.is_file()
            and p.name not in _IGNORED_HASH_FILES
            and "__pycache__" not in p.parts
        )
        if not files:
            return None
        for file_path in files:
            rel = file_path.relative_to(resolved).as_posix()
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            with file_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    hasher.update(chunk)
            hasher.update(b"\x00")
        return hasher.hexdigest()

    return None


def validate_adapter_compatibility(
    *,
    base_model: str,
    runtime_backend: str = "transformers",
    adapter_path: Optional[str | Path] = None,
    parent_model_id: Optional[str] = None,
    project_root: Optional[Path] = None,
) -> tuple[bool, str]:
    """Reject incompatible adapter-to-base pairings (e.g., Qwen3-0.6B LoRA on Qwen3.5)."""
    if not adapter_path or not str(adapter_path).strip():
        return True, "Tanpa adapter"

    clean_base = (base_model or "").strip().lower()
    clean_backend = (runtime_backend or "transformers").strip().lower()
    clean_adapter = str(adapter_path).strip()
    clean_adapter_low = clean_adapter.lower()
    clean_parent_low = (parent_model_id or "").strip().lower()

    is_qwen35 = "qwen3.5" in clean_base or "qwen35" in clean_base

    # Explicit guard: Qwen3-0.6B M1/M2 adapters are NEVER compatible with Qwen3.5
    if is_qwen35 and (
        "qwen3-0.6b" in clean_parent_low
        or any(
            legacy in clean_adapter_low
            for legacy in ("m1_bootstrap", "m2a_naive", "m2b_replay", "qwen3-0.6b", "qwen3_0.6b")
        )
    ):
        return (
            False,
            f"Adapter M1/M2 untuk Qwen/Qwen3-0.6B tidak kompatibel dengan {base_model}.",
        )

    # Reject HF PEFT directory adapters on llama.cpp unless a verified .gguf LoRA file is supplied
    if clean_backend == "llama.cpp" and not clean_adapter_low.endswith(".gguf"):
        return (
            False,
            "Backend llama.cpp tidak dapat memuat adapter HF PEFT secara langsung; "
            "diperlukan konversi GGUF LoRA terverifikasi dengan base SHA yang cocok.",
        )

    # If local adapter_config.json exists, verify base_model_name_or_path matches target base_model
    resolved = resolve_local_path(adapter_path, project_root=project_root)
    if resolved is not None and resolved.is_dir():
        cfg_file = resolved / "adapter_config.json"
        if cfg_file.is_file():
            try:
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
                adapter_base = str(cfg_data.get("base_model_name_or_path") or "").strip().lower()
                if adapter_base and adapter_base != clean_base:
                    return (
                        False,
                        f"Ketidakcocokan base model adapter: adapter dilatih pada "
                        f"'{cfg_data.get('base_model_name_or_path')}', tidak cocok dengan '{base_model}'.",
                    )
            except (OSError, json.JSONDecodeError):
                pass

    return True, "Adapter kompatibel"


def resolve_adapter_availability(
    version: ModelVersion,
    project_root: Optional[Path] = None,
) -> tuple[bool, str]:
    """Check whether a registered model's local GGUF or adapter files are present."""
    compat_ok, compat_msg = validate_adapter_compatibility(
        base_model=version.base_model,
        runtime_backend=version.runtime_backend,
        adapter_path=version.adapter_path,
        parent_model_id=version.parent_model_id,
        project_root=project_root,
    )
    if not compat_ok:
        return False, compat_msg

    if (version.runtime_backend or "transformers").strip().lower() == "llama.cpp":
        if not version.model_path:
            return False, "Path model GGUF belum dikonfigurasi"
        resolved_gguf = resolve_local_path(version.model_path, project_root=project_root)
        if resolved_gguf is None or not resolved_gguf.is_file():
            return False, f"File GGUF belum ditemukan di {version.model_path}"
        size_mib = resolved_gguf.stat().st_size / (1024 * 1024)
        return True, f"Model GGUF lokal tersedia ({size_mib:.0f} MiB, {version.quantization or 'GGUF'})"

    if not version.adapter_path:
        return True, "Base model (tanpa adapter LoRA)"
    resolved = resolve_local_path(version.adapter_path, project_root=project_root)
    if resolved is None or not resolved.exists():
        return False, f"Adapter belum ditemukan di {version.adapter_path}"
    if resolved.is_file():
        return True, "File adapter lokal ditemukan"
    files = [
        p
        for p in resolved.iterdir()
        if p.is_file() and p.name not in _IGNORED_HASH_FILES
    ]
    if not files:
        return False, f"Folder adapter kosong: {version.adapter_path}"
    return True, f"Adapter lokal tersedia ({len(files)} file)"


class ModelRegistry:
    """Manages registered base & LoRA model versions in ``data/cassandra.db``."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._project_root = project_root or PROJECT_ROOT
        # Reuse ExperienceStore's single unified non-destructive schema setup
        ExperienceStore(db_path=self._db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def project_root(self) -> Path:
        return self._project_root

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> ModelVersion:
        keys = set(row.keys())
        return ModelVersion(
            model_id=str(row["model_id"]),
            display_name=str(row["display_name"]),
            base_model=str(row["base_model"]),
            base_model_revision=(
                str(row["base_model_revision"])
                if row["base_model_revision"] is not None
                else None
            ),
            adapter_path=(
                str(row["adapter_path"]) if row["adapter_path"] is not None else None
            ),
            adapter_sha256=(
                str(row["adapter_sha256"])
                if row["adapter_sha256"] is not None
                else None
            ),
            training_stage=str(row["training_stage"]),
            parent_model_id=(
                str(row["parent_model_id"])
                if row["parent_model_id"] is not None
                else None
            ),
            registration_timestamp=str(row["registration_timestamp"]),
            evaluation_report_path=(
                str(row["evaluation_report_path"])
                if row["evaluation_report_path"] is not None
                else None
            ),
            active_status=bool(row["active_status"]),
            notes=str(row["notes"] or ""),
            runtime_backend=(
                str(row["runtime_backend"] or "transformers")
                if "runtime_backend" in keys
                else "transformers"
            ),
            quantization=(
                str(row["quantization"])
                if "quantization" in keys and row["quantization"] is not None
                else None
            ),
            model_path=(
                str(row["model_path"])
                if "model_path" in keys and row["model_path"] is not None
                else None
            ),
            model_sha256=(
                str(row["model_sha256"])
                if "model_sha256" in keys and row["model_sha256"] is not None
                else None
            ),
            context_length=(
                int(row["context_length"])
                if "context_length" in keys and row["context_length"] is not None
                else None
            ),
            runtime_version=(
                str(row["runtime_version"])
                if "runtime_version" in keys and row["runtime_version"] is not None
                else None
            ),
            status=(
                str(row["model_status"] or "stable")
                if "model_status" in keys
                else "stable"
            ),
        )

    @staticmethod
    def _row_to_switch_event(row: sqlite3.Row) -> ModelSwitchEvent:
        return ModelSwitchEvent(
            event_id=str(row["event_id"]),
            timestamp=str(row["timestamp"]),
            from_model_id=(
                str(row["from_model_id"])
                if row["from_model_id"] is not None
                else None
            ),
            to_model_id=str(row["to_model_id"]),
            status=str(row["status"]),
            reason=str(row["reason"] or ""),
        )

    def register_model(
        self,
        *,
        model_id: str,
        display_name: str,
        base_model: str,
        base_model_revision: Optional[str] = None,
        adapter_path: Optional[str | Path] = None,
        adapter_sha256: Optional[str] = None,
        training_stage: str = "base",
        parent_model_id: Optional[str] = None,
        evaluation_report_path: Optional[str | Path] = None,
        notes: str = "",
        set_active: bool = False,
        registration_timestamp: Optional[str] = None,
        runtime_backend: str = "transformers",
        quantization: Optional[str] = None,
        model_path: Optional[str | Path] = None,
        model_sha256: Optional[str] = None,
        context_length: Optional[int] = None,
        runtime_version: Optional[str] = None,
        status: str = "stable",
    ) -> ModelVersion:
        """Register or update a model/adapter entry in ``model_registry``."""
        clean_id = (model_id or "").strip()
        clean_name = (display_name or "").strip() or clean_id
        clean_base = (base_model or "").strip()
        if not clean_id:
            raise ValueError("model_id must not be empty.")
        if not clean_base:
            raise ValueError("base_model must not be empty.")

        clean_rev = (base_model_revision or "").strip() or None
        clean_adapter = str(adapter_path).strip() if adapter_path is not None else ""
        clean_adapter_val: Optional[str] = clean_adapter or None
        clean_stage = (training_stage or "base").strip() or "base"
        clean_parent = (parent_model_id or "").strip() or None
        clean_eval = (
            str(evaluation_report_path).strip()
            if evaluation_report_path is not None
            else ""
        )
        clean_eval_val: Optional[str] = clean_eval or None
        clean_notes = (notes or "").strip()
        clean_backend = (runtime_backend or "transformers").strip().lower() or "transformers"
        clean_quant = (quantization or "").strip() or None
        clean_model_path = (
            str(model_path).strip()
            if model_path is not None and str(model_path).strip()
            else None
        )
        clean_model_sha = (model_sha256 or "").strip() or None
        clean_ctx = int(context_length) if context_length is not None else None
        clean_rt_ver = (runtime_version or "").strip() or None
        clean_status = (status or "stable").strip().lower() or "stable"

        computed_sha = (adapter_sha256 or "").strip() or compute_adapter_sha256(
            clean_adapter_val, project_root=self._project_root
        )
        ts = (registration_timestamp or "").strip() or utc_now_iso()

        with self._transaction() as conn:
            existing = conn.execute(
                """
                SELECT active_status, registration_timestamp, model_sha256, runtime_version
                FROM model_registry WHERE model_id = ?
                """,
                (clean_id,),
            ).fetchone()

            if set_active:
                conn.execute("UPDATE model_registry SET active_status = 0")
                active_int = 1
            elif existing is not None:
                active_int = int(existing["active_status"])
            else:
                active_int = 0

            # Preserve previously measured runtime metadata if config doesn't override it
            if existing is not None:
                if clean_model_sha is None and existing["model_sha256"] is not None:
                    clean_model_sha = str(existing["model_sha256"])
                if clean_rt_ver is None and existing["runtime_version"] is not None:
                    clean_rt_ver = str(existing["runtime_version"])

            if existing is not None:
                conn.execute(
                    """
                    UPDATE model_registry
                    SET display_name = ?,
                        base_model = ?,
                        base_model_revision = ?,
                        adapter_path = ?,
                        adapter_sha256 = ?,
                        training_stage = ?,
                        parent_model_id = ?,
                        evaluation_report_path = ?,
                        active_status = ?,
                        notes = ?,
                        runtime_backend = ?,
                        quantization = ?,
                        model_path = ?,
                        model_sha256 = ?,
                        context_length = ?,
                        runtime_version = ?,
                        model_status = ?
                    WHERE model_id = ?
                    """,
                    (
                        clean_name,
                        clean_base,
                        clean_rev,
                        clean_adapter_val,
                        computed_sha,
                        clean_stage,
                        clean_parent,
                        clean_eval_val,
                        active_int,
                        clean_notes,
                        clean_backend,
                        clean_quant,
                        clean_model_path,
                        clean_model_sha,
                        clean_ctx,
                        clean_rt_ver,
                        clean_status,
                        clean_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO model_registry (
                        model_id,
                        display_name,
                        base_model,
                        base_model_revision,
                        adapter_path,
                        adapter_sha256,
                        training_stage,
                        parent_model_id,
                        registration_timestamp,
                        evaluation_report_path,
                        active_status,
                        notes,
                        runtime_backend,
                        quantization,
                        model_path,
                        model_sha256,
                        context_length,
                        runtime_version,
                        model_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_id,
                        clean_name,
                        clean_base,
                        clean_rev,
                        clean_adapter_val,
                        computed_sha,
                        clean_stage,
                        clean_parent,
                        ts,
                        clean_eval_val,
                        active_int,
                        clean_notes,
                        clean_backend,
                        clean_quant,
                        clean_model_path,
                        clean_model_sha,
                        clean_ctx,
                        clean_rt_ver,
                        clean_status,
                    ),
                )

            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (clean_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_model(row)

    def update_runtime_metadata(
        self,
        model_id: str,
        *,
        runtime_version: Optional[str] = None,
        model_sha256: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Optional[ModelVersion]:
        """Update observed runtime version, GGUF SHA-256, or status for a model."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            if row is None:
                return None
            new_rt = (
                runtime_version.strip()
                if runtime_version is not None and runtime_version.strip()
                else row["runtime_version"]
            )
            new_sha = (
                model_sha256.strip()
                if model_sha256 is not None and model_sha256.strip()
                else row["model_sha256"]
            )
            new_status = (
                status.strip().lower()
                if status is not None and status.strip()
                else row["model_status"]
            )
            conn.execute(
                """
                UPDATE model_registry
                SET runtime_version = ?, model_sha256 = ?, model_status = ?
                WHERE model_id = ?
                """,
                (new_rt, new_sha, new_status, model_id),
            )
            updated = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            return self._row_to_model(updated) if updated is not None else None

    def remove_model(self, model_id: str) -> bool:
        """Delete a model registration entry without touching inference logs or personal data."""
        clean_id = (model_id or "").strip()
        if not clean_id:
            return False
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM model_registry WHERE model_id = ?",
                (clean_id,),
            )
            return cur.rowcount > 0

    def prune_unlisted_models(self, keep_model_ids: list[str] | set[str]) -> list[str]:
        """Remove obsolete/unlisted model_registry entries while preserving all user data/logs."""
        keep = {str(mid).strip() for mid in keep_model_ids if str(mid).strip()}
        if not keep:
            return []
        removed: list[str] = []
        with self._transaction() as conn:
            rows = conn.execute("SELECT model_id FROM model_registry").fetchall()
            for r in rows:
                mid = str(r["model_id"])
                if mid not in keep:
                    conn.execute("DELETE FROM model_registry WHERE model_id = ?", (mid,))
                    removed.append(mid)
        if removed:
            logger.info("Pruned obsolete models from model_registry: %s", removed)
        return removed

    def sync_from_config(
        self,
        config: Optional[dict[str, Any]],
        *,
        prune_unlisted: bool = False,
    ) -> list[ModelVersion]:
        """Synchronize configured models into SQLite without touching personal data."""
        cfg = config or {}
        reg_cfg = cfg.get("model_registry", {})
        entries = reg_cfg.get("registered_models") or []
        configured_ids: list[str] = []

        if not entries:
            lc_cfg = cfg.get("llama_cpp", {}) if isinstance(cfg.get("llama_cpp"), dict) else {}
            default_id = str(
                reg_cfg.get("default_active_model_id")
                or lc_cfg.get("model_alias")
                or "qwen35-4b-q4-k-m"
            )
            base_id = str(
                lc_cfg.get("base_model")
                or cfg.get("model", {}).get("base_model")
                or "Qwen/Qwen3.5-4B"
            )
            self.register_model(
                model_id=default_id,
                display_name="Qwen3.5-4B Q4_K_M",
                base_model=base_id,
                runtime_backend="llama.cpp",
                quantization=str(lc_cfg.get("quantization", "Q4_K_M")),
                model_path=lc_cfg.get("model_path", "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf"),
                model_sha256=lc_cfg.get("expected_sha256"),
                context_length=int(lc_cfg.get("context_length", 4096)),
                training_stage="base",
                status="stable",
                notes="Model utama lokal CASSANDRA (llama.cpp CUDA).",
            )
            configured_ids.append(default_id)
        else:
            for item in entries:
                if not isinstance(item, dict) or not item.get("model_id"):
                    continue
                mid = str(item["model_id"])
                configured_ids.append(mid)
                self.register_model(
                    model_id=mid,
                    display_name=str(item.get("display_name") or mid),
                    base_model=str(
                        item.get("base_model")
                        or cfg.get("model", {}).get("base_model")
                        or "Qwen/Qwen3.5-4B"
                    ),
                    base_model_revision=item.get("base_model_revision"),
                    adapter_path=item.get("adapter_path"),
                    adapter_sha256=item.get("adapter_sha256"),
                    training_stage=str(item.get("training_stage", "base")),
                    parent_model_id=item.get("parent_model_id"),
                    evaluation_report_path=item.get("evaluation_report_path"),
                    notes=str(item.get("notes", "")),
                    set_active=False,
                    runtime_backend=str(item.get("runtime_backend", "llama.cpp")),
                    quantization=item.get("quantization"),
                    model_path=item.get("model_path"),
                    model_sha256=item.get("model_sha256"),
                    context_length=item.get("context_length"),
                    runtime_version=item.get("runtime_version"),
                    status=str(item.get("status", "stable")),
                )

        if prune_unlisted and configured_ids:
            self.prune_unlisted_models(configured_ids)

        # Ensure exactly one valid active model if none is active yet
        if self.get_active_model() is None:
            default_id = str(
                reg_cfg.get("default_active_model_id")
                or (configured_ids[0] if configured_ids else "qwen35-4b-q4-k-m")
            )
            if self.get_model(default_id) is not None:
                self.set_active_model(default_id)
            else:
                models = self.list_models()
                if models:
                    self.set_active_model(models[0].model_id)

        return self.list_models()

    def get_model(self, model_id: str) -> Optional[ModelVersion]:
        """Look up one registered model version by model_id."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            return self._row_to_model(row) if row is not None else None

    def list_models(self) -> list[ModelVersion]:
        """List all registered models (active first, then registration order)."""
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM model_registry
                ORDER BY active_status DESC, registration_timestamp ASC, model_id ASC
                """
            ).fetchall()
            return [self._row_to_model(r) for r in rows]

    def get_active_model(self) -> Optional[ModelVersion]:
        """Return the currently active model version, if any."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry WHERE active_status = 1 LIMIT 1"
            ).fetchone()
            return self._row_to_model(row) if row is not None else None

    def set_active_model(self, model_id: str) -> ModelVersion:
        """Atomically mark exactly one registered model as active."""
        with self._transaction() as conn:
            exists = conn.execute(
                "SELECT model_id FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            if exists is None:
                raise ValueError(f"Model '{model_id}' is not registered.")
            conn.execute("UPDATE model_registry SET active_status = 0")
            conn.execute(
                "UPDATE model_registry SET active_status = 1 WHERE model_id = ?",
                (model_id,),
            )
            row = conn.execute(
                "SELECT * FROM model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_model(row)

    def get_fallback_model(
        self, config: Optional[dict[str, Any]] = None
    ) -> Optional[ModelVersion]:
        """Return the configured fallback model version, or None when single-model mode has no fallback."""
        cfg = config or {}
        reg_cfg = cfg.get("model_registry", {})
        if isinstance(reg_cfg, dict) and "fallback_model_id" in reg_cfg:
            raw_fb = reg_cfg.get("fallback_model_id")
            if raw_fb is None or not str(raw_fb).strip():
                return None
            return self.get_model(str(raw_fb).strip())
        models = self.list_models()
        for m in models:
            if not m.adapter_path:
                return m
        return models[0] if models else None

    def record_switch_event(
        self,
        *,
        from_model_id: Optional[str],
        to_model_id: str,
        status: str,
        reason: str = "",
    ) -> ModelSwitchEvent:
        """Persist an audit record for a model switch or fallback event."""
        clean_status = (status or "").strip().lower()
        if clean_status not in VALID_SWITCH_STATUSES:
            raise ValueError(f"Unsupported switch status: {status!r}")
        ev_id = str(uuid.uuid4())
        ts = utc_now_iso()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO model_switch_events (
                    event_id,
                    timestamp,
                    from_model_id,
                    to_model_id,
                    status,
                    reason
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ev_id,
                    ts,
                    (from_model_id or "").strip() or None,
                    to_model_id.strip(),
                    clean_status,
                    (reason or "").strip(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM model_switch_events WHERE event_id = ?",
                (ev_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_switch_event(row)

    def list_switch_events(self, limit: int = 50) -> list[ModelSwitchEvent]:
        """List recent model switch and fallback events newest first."""
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM model_switch_events
                ORDER BY timestamp DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [self._row_to_switch_event(r) for r in rows]

    def export_registry_json(
        self,
        output_path: Optional[Path | str] = None,
    ) -> Path:
        """Export model registry metadata and switch history to local JSON."""
        target = (
            Path(output_path)
            if output_path is not None
            else DEFAULT_MONITORING_EXPORT_DIR / "cassandra_model_registry.json"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        models = [asdict(m) for m in self.list_models()]
        switches = [asdict(ev) for ev in self.list_switch_events(limit=100)]
        payload = {
            "exported_at_utc": utc_now_iso(),
            "auto_uploaded": False,
            "contains_raw_conversations": False,
            "model_count": len(models),
            "models": models,
            "recent_switch_events": switches,
        }
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.info("Exported model registry JSON (%d models) to %s", len(models), target.name)
        return target
