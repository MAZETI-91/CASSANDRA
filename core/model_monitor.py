"""Privacy-first local Model Monitoring & Telemetry Engine for CASSANDRA (M4).

Records metadata-only inference logs in ``data/cassandra.db``, aggregates
separate transparent dashboard metrics (explicitly avoiding any combined
"model quality score"), works gracefully with or without CUDA, and exports
local metadata CSV/JSON files without ever writing raw prompts, responses, or
journal text.
"""

from __future__ import annotations

import csv
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional

from continual_learning.experience_store import (
    DEFAULT_DB_PATH,
    ExperienceStore,
    FeedbackType,
    utc_now_iso,
)
from core.model_loader import MemorySnapshot, measure_memory_snapshot
from core.model_registry import (
    DEFAULT_MONITORING_EXPORT_DIR,
    ModelRegistry,
    ModelSwitchEvent,
    ModelVersion,
)
from core.prompt_manager import PROMPT_VERSION
from core.safety import SAFETY_POLICY_VERSION

logger = logging.getLogger(__name__)

VALID_INFERENCE_STATUSES: frozenset[str] = frozenset(
    {"success", "safety_intercepted", "error", "cancelled"}
)

POSITIVE_FEEDBACK_NOTE_ID: str = (
    "Persentase feedback positif hanya dihitung dari interaksi yang diberi "
    "penilaian eksplisit oleh pengguna (bukan seluruh percakapan) dan bukan "
    "merupakan skor kualitas klinis."
)


class TimeFilter(str, Enum):
    """Time range filters supported by the Model Monitoring dashboard."""

    LAST_24H = "24h"
    LAST_7D = "7d"
    LAST_30D = "30d"
    ALL_TIME = "all"


@dataclass(frozen=True)
class InferenceLogRecord:
    """Metadata-only record of one local inference request (no raw content)."""

    request_id: str
    timestamp: str
    model_id: str
    adapter_sha256: Optional[str]
    prompt_version: str
    safety_policy_version: str
    device: str
    inference_status: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    tokens_per_second: Optional[float]
    peak_vram_mb: Optional[float]
    available_system_ram_mb: Optional[float]
    error_type: Optional[str]
    runtime_backend: str = "transformers"
    runtime_version: Optional[str] = None
    model_sha256: Optional[str] = None


@dataclass(frozen=True)
class ModelUsageEntry:
    """Historical usage summary for one model_id seen in inference logs."""

    model_id: str
    display_name: str
    training_stage: str
    total_inferences: int
    success_count: int
    error_count: int
    avg_latency_ms: Optional[float]
    last_used_timestamp: Optional[str]


@dataclass(frozen=True)
class MonitoringSummary:
    """Separate, transparent monitoring metrics for the dashboard (no composite score)."""

    time_filter: TimeFilter
    privacy_mode: bool
    active_model: Optional[ModelVersion]
    loader_state: str
    loader_last_error: Optional[str]
    total_inferences: int
    successful_inferences: int
    model_success_count: int
    safety_intercepted_count: int
    error_count: int
    cancelled_count: int
    avg_latency_ms: Optional[float]
    avg_tokens_per_second: Optional[float]
    cuda_available: bool
    vram_allocated_mb: Optional[float]
    vram_free_mb: Optional[float]
    vram_total_mb: Optional[float]
    ram_available_mb: Optional[float]
    ram_total_mb: Optional[float]
    positive_feedback_count: int
    negative_feedback_count: int
    total_explicit_feedback_count: int
    positive_feedback_pct: Optional[float]
    positive_feedback_note: str
    recent_inferences: tuple[InferenceLogRecord, ...]
    model_usage_history: tuple[ModelUsageEntry, ...]
    recent_switch_events: tuple[ModelSwitchEvent, ...]


def _cutoff_iso_for_filter(time_filter: TimeFilter | str) -> Optional[str]:
    tf = (
        time_filter
        if isinstance(time_filter, TimeFilter)
        else TimeFilter(str(time_filter).strip().lower())
    )
    now = datetime.now(timezone.utc)
    if tf == TimeFilter.LAST_24H:
        return (now - timedelta(hours=24)).isoformat(timespec="microseconds")
    if tf == TimeFilter.LAST_7D:
        return (now - timedelta(days=7)).isoformat(timespec="microseconds")
    if tf == TimeFilter.LAST_30D:
        return (now - timedelta(days=30)).isoformat(timespec="microseconds")
    return None


class ModelMonitor:
    """Privacy-first local inference monitor backed by ``data/cassandra.db``."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        *,
        privacy_mode: bool = True,
        default_export_dir: Optional[Path | str] = None,
        registry: Optional[ModelRegistry] = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._privacy_mode = bool(privacy_mode)
        self._default_export_dir = (
            Path(default_export_dir)
            if default_export_dir is not None
            else DEFAULT_MONITORING_EXPORT_DIR
        )
        # Ensure unified non-destructive schema is ready
        ExperienceStore(db_path=self._db_path)
        self._registry = registry or ModelRegistry(db_path=self._db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def privacy_mode(self) -> bool:
        """When True (default), raw prompt/response/journal text is never logged."""
        return self._privacy_mode

    @property
    def default_export_dir(self) -> Path:
        return self._default_export_dir

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_log(row: sqlite3.Row) -> InferenceLogRecord:
        keys = set(row.keys())
        return InferenceLogRecord(
            request_id=str(row["request_id"]),
            timestamp=str(row["timestamp"]),
            model_id=str(row["model_id"]),
            adapter_sha256=(
                str(row["adapter_sha256"])
                if row["adapter_sha256"] is not None
                else None
            ),
            prompt_version=str(row["prompt_version"]),
            safety_policy_version=str(row["safety_policy_version"]),
            device=str(row["device"]),
            inference_status=str(row["inference_status"]),
            latency_ms=float(row["latency_ms"]),
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            tokens_per_second=(
                float(row["tokens_per_second"])
                if row["tokens_per_second"] is not None
                else None
            ),
            peak_vram_mb=(
                float(row["peak_vram_mb"])
                if row["peak_vram_mb"] is not None
                else None
            ),
            available_system_ram_mb=(
                float(row["available_system_ram_mb"])
                if row["available_system_ram_mb"] is not None
                else None
            ),
            error_type=(
                str(row["error_type"]) if row["error_type"] is not None else None
            ),
            runtime_backend=(
                str(row["runtime_backend"] or "transformers")
                if "runtime_backend" in keys
                else "transformers"
            ),
            runtime_version=(
                str(row["runtime_version"])
                if "runtime_version" in keys and row["runtime_version"] is not None
                else None
            ),
            model_sha256=(
                str(row["model_sha256"])
                if "model_sha256" in keys and row["model_sha256"] is not None
                else None
            ),
        )

    def log_inference(
        self,
        *,
        model_id: str,
        inference_status: str,
        latency_ms: float,
        request_id: Optional[str] = None,
        timestamp: Optional[str] = None,
        adapter_sha256: Optional[str] = None,
        prompt_version: str = PROMPT_VERSION,
        safety_policy_version: str = SAFETY_POLICY_VERSION,
        device: str = "cuda:0",
        input_tokens: int = 0,
        output_tokens: int = 0,
        tokens_per_second: Optional[float] = None,
        peak_vram_mb: Optional[float] = None,
        available_system_ram_mb: Optional[float] = None,
        error_type: Optional[str] = None,
        runtime_backend: str = "transformers",
        runtime_version: Optional[str] = None,
        model_sha256: Optional[str] = None,
        torch_module: Any = None,
    ) -> Optional[InferenceLogRecord]:
        """Record metadata for one inference event without ever failing inference.

        Structurally accepts ONLY metadata fields (no prompt/response text).
        """
        try:
            req_id = (request_id or "").strip() or str(uuid.uuid4())
            ts = (timestamp or "").strip() or utc_now_iso()
            status = (inference_status or "").strip().lower()
            if status not in VALID_INFERENCE_STATUSES:
                status = "error"

            avail_ram = available_system_ram_mb
            if avail_ram is None:
                snap = measure_memory_snapshot(
                    torch_module=torch_module, allow_import=False
                )
                avail_ram = snap.ram_available_mb

            tps = tokens_per_second
            if tps is None and output_tokens > 0 and latency_ms > 0:
                tps = round(output_tokens / (latency_ms / 1000.0), 2)

            # Sanitize error_type to a short class/code string (never raw text)
            clean_error_type = (
                str(error_type).strip().splitlines()[0][:80]
                if error_type is not None and str(error_type).strip()
                else None
            )
            clean_backend = (runtime_backend or "transformers").strip().lower() or "transformers"
            clean_rt_ver = (
                str(runtime_version).strip()[:120]
                if runtime_version is not None and str(runtime_version).strip()
                else None
            )
            clean_model_sha = (
                str(model_sha256).strip()[:128]
                if model_sha256 is not None and str(model_sha256).strip()
                else None
            )

            with self._transaction() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO inference_logs (
                        request_id,
                        timestamp,
                        model_id,
                        adapter_sha256,
                        prompt_version,
                        safety_policy_version,
                        device,
                        inference_status,
                        latency_ms,
                        input_tokens,
                        output_tokens,
                        tokens_per_second,
                        peak_vram_mb,
                        available_system_ram_mb,
                        error_type,
                        runtime_backend,
                        runtime_version,
                        model_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        req_id,
                        ts,
                        (model_id or "unknown").strip(),
                        (adapter_sha256 or "").strip() or None,
                        (prompt_version or PROMPT_VERSION).strip(),
                        (safety_policy_version or SAFETY_POLICY_VERSION).strip(),
                        (device or "unknown").strip(),
                        status,
                        round(max(0.0, float(latency_ms)), 2),
                        max(0, int(input_tokens)),
                        max(0, int(output_tokens)),
                        round(float(tps), 2) if tps is not None else None,
                        round(float(peak_vram_mb), 2)
                        if peak_vram_mb is not None
                        else None,
                        round(float(avail_ram), 2) if avail_ram is not None else None,
                        clean_error_type,
                        clean_backend,
                        clean_rt_ver,
                        clean_model_sha,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM inference_logs WHERE request_id = ?",
                    (req_id,),
                ).fetchone()
                return self._row_to_log(row) if row is not None else None
        except Exception as exc:
            # Monitoring MUST NEVER break or block inference
            logger.warning("Non-fatal monitoring log error: %s", exc)
            return None

    def list_inference_logs(
        self,
        *,
        time_filter: TimeFilter | str = TimeFilter.ALL_TIME,
        model_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[InferenceLogRecord]:
        """Query metadata-only inference logs with optional time/model filters."""
        cutoff = _cutoff_iso_for_filter(time_filter)
        clauses: list[str] = []
        params: list[object] = []

        if cutoff is not None:
            clauses.append("timestamp >= ?")
            params.append(cutoff)
        if model_id is not None and model_id.strip():
            clauses.append("model_id = ?")
            params.append(model_id.strip())

        sql = "SELECT * FROM inference_logs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY timestamp DESC, rowid DESC"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._transaction() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_log(r) for r in rows]

    def get_dashboard_metrics(
        self,
        *,
        time_filter: TimeFilter | str = TimeFilter.ALL_TIME,
        active_model: Optional[ModelVersion] = None,
        loader_state: str = "unloaded",
        loader_last_error: Optional[str] = None,
        memory_snapshot: Optional[MemorySnapshot] = None,
        torch_module: Any = None,
        recent_limit: int = 20,
    ) -> MonitoringSummary:
        """Compute separate transparent dashboard metrics for the selected window."""
        tf = (
            time_filter
            if isinstance(time_filter, TimeFilter)
            else TimeFilter(str(time_filter).strip().lower())
        )
        cutoff = _cutoff_iso_for_filter(tf)
        resolved_active = active_model or self._registry.get_active_model()

        # Live RAM/VRAM snapshot (gracefully handles missing CUDA and llama.cpp without PyTorch)
        if memory_snapshot is not None:
            snap = memory_snapshot
        elif (
            torch_module is None
            and resolved_active is not None
            and resolved_active.runtime_backend == "llama.cpp"
        ):
            from core.backends.llama_cpp_backend import measure_llama_memory_snapshot

            snap = measure_llama_memory_snapshot()
        else:
            snap = measure_memory_snapshot(torch_module=torch_module)
        cuda_available = snap.vram_total_mb is not None

        with self._transaction() as conn:
            time_clause = "WHERE timestamp >= ?" if cutoff is not None else ""
            time_params: tuple[object, ...] = (cutoff,) if cutoff is not None else ()

            agg = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_cnt,
                    SUM(CASE WHEN inference_status = 'success' THEN 1 ELSE 0 END) AS model_ok_cnt,
                    SUM(CASE WHEN inference_status = 'safety_intercepted' THEN 1 ELSE 0 END) AS safety_cnt,
                    SUM(CASE WHEN inference_status = 'error' THEN 1 ELSE 0 END) AS error_cnt,
                    SUM(CASE WHEN inference_status = 'cancelled' THEN 1 ELSE 0 END) AS cancel_cnt,
                    AVG(CASE WHEN inference_status IN ('success', 'safety_intercepted') THEN latency_ms END) AS avg_lat,
                    AVG(CASE WHEN inference_status = 'success' AND tokens_per_second IS NOT NULL THEN tokens_per_second END) AS avg_tps
                FROM inference_logs
                {time_clause}
                """,
                time_params,
            ).fetchone()

            total_inf = int(agg["total_cnt"] or 0)
            model_ok = int(agg["model_ok_cnt"] or 0)
            safety_cnt = int(agg["safety_cnt"] or 0)
            error_cnt = int(agg["error_cnt"] or 0)
            cancel_cnt = int(agg["cancel_cnt"] or 0)
            successful_inf = model_ok + safety_cnt
            avg_lat = round(float(agg["avg_lat"]), 2) if agg["avg_lat"] is not None else None
            avg_tps = round(float(agg["avg_tps"]), 2) if agg["avg_tps"] is not None else None

            # Explicit feedback aggregation (never counting ordinary chats)
            fb_agg = conn.execute(
                f"""
                SELECT
                    SUM(CASE WHEN feedback_type IN (?, ?) THEN 1 ELSE 0 END) AS pos_cnt,
                    SUM(CASE WHEN feedback_type IN (?, ?) THEN 1 ELSE 0 END) AS neg_cnt,
                    COUNT(*) AS total_fb
                FROM feedback_records
                {time_clause}
                """,
                (
                    FeedbackType.HELPFUL.value,
                    FeedbackType.LEARNING_EXAMPLE.value,
                    FeedbackType.NOT_HELPFUL.value,
                    FeedbackType.CORRECTION.value,
                    *time_params,
                ),
            ).fetchone()

            pos_cnt = int(fb_agg["pos_cnt"] or 0)
            neg_cnt = int(fb_agg["neg_cnt"] or 0)
            total_fb = int(fb_agg["total_fb"] or 0)
            pos_pct = (
                round((pos_cnt / total_fb) * 100.0, 1) if total_fb > 0 else None
            )

            # Per-model historical usage (across filtered window)
            model_rows = conn.execute(
                f"""
                SELECT
                    l.model_id AS model_id,
                    COALESCE(r.display_name, l.model_id) AS display_name,
                    COALESCE(r.training_stage, 'unknown') AS training_stage,
                    COUNT(*) AS total_inf,
                    SUM(CASE WHEN l.inference_status IN ('success', 'safety_intercepted') THEN 1 ELSE 0 END) AS ok_cnt,
                    SUM(CASE WHEN l.inference_status = 'error' THEN 1 ELSE 0 END) AS err_cnt,
                    AVG(CASE WHEN l.inference_status = 'success' THEN l.latency_ms END) AS avg_lat,
                    MAX(l.timestamp) AS last_used
                FROM inference_logs l
                LEFT JOIN model_registry r ON r.model_id = l.model_id
                {('WHERE l.timestamp >= ?' if cutoff is not None else '')}
                GROUP BY l.model_id
                ORDER BY last_used DESC
                """,
                time_params,
            ).fetchall()

            usage_history = tuple(
                ModelUsageEntry(
                    model_id=str(r["model_id"]),
                    display_name=str(r["display_name"]),
                    training_stage=str(r["training_stage"]),
                    total_inferences=int(r["total_inf"] or 0),
                    success_count=int(r["ok_cnt"] or 0),
                    error_count=int(r["err_cnt"] or 0),
                    avg_latency_ms=(
                        round(float(r["avg_lat"]), 2)
                        if r["avg_lat"] is not None
                        else None
                    ),
                    last_used_timestamp=(
                        str(r["last_used"]) if r["last_used"] is not None else None
                    ),
                )
                for r in model_rows
            )

        recent_logs = tuple(
            self.list_inference_logs(time_filter=tf, limit=recent_limit)
        )
        recent_switches = tuple(self._registry.list_switch_events(limit=20))

        return MonitoringSummary(
            time_filter=tf,
            privacy_mode=self._privacy_mode,
            active_model=resolved_active,
            loader_state=loader_state,
            loader_last_error=loader_last_error,
            total_inferences=total_inf,
            successful_inferences=successful_inf,
            model_success_count=model_ok,
            safety_intercepted_count=safety_cnt,
            error_count=error_cnt,
            cancelled_count=cancel_cnt,
            avg_latency_ms=avg_lat,
            avg_tokens_per_second=avg_tps,
            cuda_available=cuda_available,
            vram_allocated_mb=snap.vram_allocated_mb,
            vram_free_mb=snap.vram_free_mb,
            vram_total_mb=snap.vram_total_mb,
            ram_available_mb=snap.ram_available_mb,
            ram_total_mb=snap.ram_total_mb,
            positive_feedback_count=pos_cnt,
            negative_feedback_count=neg_cnt,
            total_explicit_feedback_count=total_fb,
            positive_feedback_pct=pos_pct,
            positive_feedback_note=POSITIVE_FEEDBACK_NOTE_ID,
            recent_inferences=recent_logs,
            model_usage_history=usage_history,
            recent_switch_events=recent_switches,
        )

    # ------------------------------------------------------------------
    # Local metadata-only exports (NEVER raw chat/journal text, NEVER uploaded)
    # ------------------------------------------------------------------

    def export_inference_metrics_csv(
        self,
        output_path: Optional[Path | str] = None,
        *,
        time_filter: TimeFilter | str = TimeFilter.ALL_TIME,
    ) -> Path:
        """Export metadata-only inference logs to local CSV."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        target = (
            Path(output_path)
            if output_path is not None
            else self._default_export_dir / f"inference_metrics_{stamp}.csv"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        logs = self.list_inference_logs(time_filter=time_filter)

        fieldnames = [
            "request_id",
            "timestamp",
            "model_id",
            "runtime_backend",
            "runtime_version",
            "model_sha256",
            "adapter_sha256",
            "prompt_version",
            "safety_policy_version",
            "device",
            "inference_status",
            "latency_ms",
            "input_tokens",
            "output_tokens",
            "tokens_per_second",
            "peak_vram_mb",
            "available_system_ram_mb",
            "error_type",
        ]
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for item in logs:
                writer.writerow(
                    {
                        "request_id": item.request_id,
                        "timestamp": item.timestamp,
                        "model_id": item.model_id,
                        "runtime_backend": item.runtime_backend,
                        "runtime_version": item.runtime_version or "",
                        "model_sha256": item.model_sha256 or "",
                        "adapter_sha256": item.adapter_sha256 or "",
                        "prompt_version": item.prompt_version,
                        "safety_policy_version": item.safety_policy_version,
                        "device": item.device,
                        "inference_status": item.inference_status,
                        "latency_ms": item.latency_ms,
                        "input_tokens": item.input_tokens,
                        "output_tokens": item.output_tokens,
                        "tokens_per_second": (
                            item.tokens_per_second
                            if item.tokens_per_second is not None
                            else ""
                        ),
                        "peak_vram_mb": (
                            item.peak_vram_mb if item.peak_vram_mb is not None else ""
                        ),
                        "available_system_ram_mb": (
                            item.available_system_ram_mb
                            if item.available_system_ram_mb is not None
                            else ""
                        ),
                        "error_type": item.error_type or "",
                    }
                )
        logger.info("Exported %d inference metric rows to %s", len(logs), target.name)
        return target

    def export_model_registry_json(
        self,
        output_path: Optional[Path | str] = None,
    ) -> Path:
        """Export model registry metadata to local JSON."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        target = (
            Path(output_path)
            if output_path is not None
            else self._default_export_dir / f"model_registry_{stamp}.json"
        )
        return self._registry.export_registry_json(output_path=target)

    def export_feedback_summary_csv(
        self,
        output_path: Optional[Path | str] = None,
        *,
        time_filter: TimeFilter | str = TimeFilter.ALL_TIME,
    ) -> Path:
        """Export metadata-only explicit feedback summary to local CSV (NO raw text)."""
        cutoff = _cutoff_iso_for_filter(time_filter)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        target = (
            Path(output_path)
            if output_path is not None
            else self._default_export_dir / f"feedback_summary_{stamp}.csv"
        )
        target.parent.mkdir(parents=True, exist_ok=True)

        time_clause = "WHERE timestamp >= ?" if cutoff is not None else ""
        params: tuple[object, ...] = (cutoff,) if cutoff is not None else ()

        with self._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    COALESCE(model_id, 'unattributed') AS model_id,
                    feedback_type,
                    preference_category,
                    COUNT(*) AS feedback_count,
                    SUM(CASE WHEN training_approved = 1 AND explicit_training_consent = 1 THEN 1 ELSE 0 END) AS approved_count,
                    SUM(CASE WHEN exported_status = 'exported' THEN 1 ELSE 0 END) AS exported_count,
                    MAX(timestamp) AS latest_timestamp
                FROM feedback_records
                {time_clause}
                GROUP BY COALESCE(model_id, 'unattributed'), feedback_type, preference_category
                ORDER BY model_id ASC, feedback_type ASC
                """,
                params,
            ).fetchall()

        fieldnames = [
            "model_id",
            "feedback_type",
            "preference_category",
            "feedback_count",
            "approved_count",
            "exported_count",
            "latest_timestamp",
        ]
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        "model_id": str(r["model_id"]),
                        "feedback_type": str(r["feedback_type"]),
                        "preference_category": str(r["preference_category"]),
                        "feedback_count": int(r["feedback_count"] or 0),
                        "approved_count": int(r["approved_count"] or 0),
                        "exported_count": int(r["exported_count"] or 0),
                        "latest_timestamp": str(r["latest_timestamp"] or ""),
                    }
                )
        logger.info("Exported %d feedback summary groups to %s", len(rows), target.name)
        return target
