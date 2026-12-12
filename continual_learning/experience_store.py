"""Local-first SQLite Experience Store for CASSANDRA (Milestone 3).

Stores ONLY interactions that the user explicitly rates, corrects, or saves as
learning examples — never silently persisting ordinary chat or journal traffic.

SECURITY & PRIVACY NOTICE:
- All data is stored locally in ``data/cassandra.db`` via Python's built-in
  ``sqlite3`` module using parameterized SQL queries and transactions.
- A standard SQLite database is NOT encrypted at rest by default; users should
  protect their Windows user account and enable disk encryption (e.g. BitLocker).
- Raw user/assistant text is never written to ordinary application logs.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Sequence

from continual_learning.user_profiles import (
    ProfileContext,
    UserProfileStore,
    profile_transaction,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "cassandra.db"
CURRENT_SCHEMA_VERSION = 1
CURRENT_MONITORING_SCHEMA_VERSION = 2


class FeedbackType(str, Enum):
    """Explicit feedback signal types supported by CASSANDRA."""

    HELPFUL = "helpful"
    NOT_HELPFUL = "not_helpful"
    CORRECTION = "correction"
    LEARNING_EXAMPLE = "learning_example"


class ExportStatus(str, Enum):
    """Export lifecycle state of a stored feedback record."""

    NOT_EXPORTED = "not_exported"
    EXPORTED = "exported"
    EXCLUDED = "excluded"


class PreferenceCategory(str, Enum):
    """Explicit user-controlled conversational preference categories."""

    GENERAL = "general"
    RESPONSE_LENGTH = "response_length"
    TONE = "tone"
    WARMTH = "warmth"
    QUESTION_FREQUENCY = "question_frequency"
    REFLECTION_STYLE = "reflection_style"
    RESPONSE_STRUCTURE = "response_structure"


VALID_FEEDBACK_TYPES: frozenset[str] = frozenset(t.value for t in FeedbackType)
VALID_EXPORT_STATUSES: frozenset[str] = frozenset(s.value for s in ExportStatus)
VALID_PREFERENCE_CATEGORIES: frozenset[str] = frozenset(
    c.value for c in PreferenceCategory
)
VALID_EXPORT_APPROVAL_STATUSES: frozenset[str] = frozenset(
    {"approved", "cancelled", "failed"}
)

_WHITESPACE_RE = re.compile(r"\s+")


class ExperienceStoreError(RuntimeError):
    """Base exception for ExperienceStore operations."""


class ValidationError(ExperienceStoreError, ValueError):
    """Raised when input data violates schema or continual-learning policy."""


class DuplicateFeedbackError(ExperienceStoreError):
    """Raised when an identical feedback record is submitted twice."""


@dataclass(frozen=True)
class FeedbackRecord:
    """Single explicit user feedback record persisted in SQLite."""

    feedback_id: str
    timestamp: str
    session_id: str
    user_message: str
    assistant_response: str
    feedback_type: str
    preferred_response: Optional[str]
    rejected_response: Optional[str]
    preference_category: str
    explicit_training_consent: bool
    training_approved: bool
    exported_status: str
    request_id: Optional[str] = None
    model_id: Optional[str] = None


@dataclass(frozen=True)
class UserPreferenceRecord:
    """Single explicit user preference setting."""

    preference_id: str
    preference_category: str
    preference_value: str
    created_at: str
    updated_at: str
    active_status: bool


@dataclass(frozen=True)
class DatasetExportRecord:
    """Metadata audit entry for a confirmed local JSONL dataset export."""

    export_id: str
    timestamp: str
    record_count: int
    dataset_hash: str
    output_path: str
    approval_status: str


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def normalize_text(text: str) -> str:
    """Normalize whitespace for stable duplicate fingerprinting."""
    return _WHITESPACE_RE.sub(" ", (text or "").strip()).lower()


def compute_interaction_fingerprint(
    session_id: str,
    user_message: str,
    assistant_response: str,
) -> str:
    """Compute a stable SHA-256 fingerprint for an exact session interaction."""
    payload = (
        f"{session_id.strip()}||"
        f"{normalize_text(user_message)}||"
        f"{normalize_text(assistant_response)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_submission_fingerprint(
    session_id: str,
    user_message: str,
    assistant_response: str,
    feedback_type: str,
    preferred_response: Optional[str],
) -> str:
    """Compute a stable SHA-256 fingerprint for duplicate submission checks."""
    payload = (
        f"{session_id.strip()}||"
        f"{normalize_text(user_message)}||"
        f"{normalize_text(assistant_response)}||"
        f"{feedback_type.strip().lower()}||"
        f"{normalize_text(preferred_response or '')}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_training_eligibility(
    feedback_type: str,
    assistant_response: str,
    preferred_response: Optional[str],
    explicit_training_consent: bool,
    training_approved: bool,
) -> None:
    """Enforce hard data-policy invariants before storing or approving records."""
    if feedback_type not in VALID_FEEDBACK_TYPES:
        raise ValidationError(f"Unsupported feedback_type: {feedback_type!r}")

    cleaned_preferred = (preferred_response or "").strip()

    if feedback_type == FeedbackType.CORRECTION.value and not cleaned_preferred:
        raise ValidationError(
            "Koreksi respons harus menyertakan jawaban yang diharapkan (preferred_response)."
        )

    if training_approved:
        if not explicit_training_consent:
            raise ValidationError(
                "Persetujuan pelatihan (training_approved) memerlukan izin eksplisit pengguna "
                "(explicit_training_consent=True)."
            )
        if not cleaned_preferred:
            raise ValidationError(
                "Contoh pelatihan yang disetujui harus memiliki preferred_response yang tidak kosong."
            )
        if (
            feedback_type == FeedbackType.NOT_HELPFUL.value
            and normalize_text(cleaned_preferred)
            == normalize_text(assistant_response)
        ):
            raise ValidationError(
                "Feedback negatif ('not_helpful') tanpa jawaban pengganti yang berbeda "
                "tidak boleh disetujui sebagai target SFT."
            )


class ExperienceStore:
    """SQLite-backed local store for explicit feedback, preferences, and exports."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        profile_context: Optional[ProfileContext] = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._profiles = UserProfileStore(self._db_path)
        self._initialize_database()
        # Without an explicit context the store serves the owner, as it did before M5.5.
        self._profile_context = profile_context or ProfileContext(
            self._profiles.get_owner().profile_id
        )

    @property
    def db_path(self) -> Path:
        """Return resolved local SQLite database path."""
        return self._db_path

    def _transaction(self) -> Any:
        """Atomic transaction scoped to the active profile via ``active_profile()``."""
        return profile_transaction(self._db_path, self._profile_context)

    def _initialize_database(self) -> None:
        """Create schema tables and apply versioned migrations idempotently."""
        from continual_learning.memory.memory_manager import (
            apply_memory_migrations,
            backup_before_migration,
        )

        backup_before_migration(self._db_path)
        with profile_transaction(self._db_path, None) as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS current_version FROM schema_migrations"
            ).fetchone()
            current_version = int(row["current_version"]) if row is not None else 0

            if current_version < 1:
                self._apply_migration_v1(conn)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (1, utc_now_iso()),
                )
                logger.info(
                    "Initialized ExperienceStore SQLite schema v1 at %s",
                    self._db_path.name,
                )

            # Non-destructive Milestone 4 monitoring & model registry migration
            self._apply_monitoring_migrations(conn)

            # Non-destructive Milestone 4.2 personal memory migration
            apply_memory_migrations(conn)

    @staticmethod
    def _apply_monitoring_migrations(conn: sqlite3.Connection) -> None:
        """Apply non-destructive M4 monitoring & model registry tables/columns."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS monitoring_schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """
        )
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS v FROM monitoring_schema_migrations"
        ).fetchone()
        mon_ver = int(row["v"]) if row is not None else 0
        if mon_ver >= CURRENT_MONITORING_SCHEMA_VERSION:
            return

        if mon_ver < 1:
            # Non-destructively link feedback_records to request_id and model_id
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(feedback_records)").fetchall()
            }
            if "request_id" not in existing_cols:
                conn.execute("ALTER TABLE feedback_records ADD COLUMN request_id TEXT")
            if "model_id" not in existing_cols:
                conn.execute("ALTER TABLE feedback_records ADD COLUMN model_id TEXT")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_feedback_request_model
                ON feedback_records (model_id, request_id)
                """
            )

            # Model registry table (base + LoRA adapter versions)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    base_model TEXT NOT NULL,
                    base_model_revision TEXT,
                    adapter_path TEXT,
                    adapter_sha256 TEXT,
                    training_stage TEXT NOT NULL DEFAULT 'base',
                    parent_model_id TEXT,
                    registration_timestamp TEXT NOT NULL,
                    evaluation_report_path TEXT,
                    active_status INTEGER NOT NULL DEFAULT 0
                        CHECK(active_status IN (0, 1)),
                    notes TEXT NOT NULL DEFAULT ''
                )
                """
            )

            # Metadata-only inference logs (NO raw prompt, response, or journal columns)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_logs (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    adapter_sha256 TEXT,
                    prompt_version TEXT NOT NULL,
                    safety_policy_version TEXT NOT NULL,
                    device TEXT NOT NULL,
                    inference_status TEXT NOT NULL
                        CHECK(inference_status IN ('success', 'safety_intercepted', 'error', 'cancelled')),
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    tokens_per_second REAL,
                    peak_vram_mb REAL,
                    available_system_ram_mb REAL,
                    error_type TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_inference_logs_timestamp
                ON inference_logs (timestamp)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_inference_logs_model_ts
                ON inference_logs (model_id, timestamp)
                """
            )

            # Audit trail for model switches and fallback recovery
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_switch_events (
                    event_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    from_model_id TEXT,
                    to_model_id TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN ('switched', 'fallback', 'failed')),
                    reason TEXT NOT NULL DEFAULT ''
                )
                """
            )

            conn.execute(
                "INSERT INTO monitoring_schema_migrations (version, applied_at) VALUES (?, ?)",
                (1, utc_now_iso()),
            )
            logger.info("Applied non-destructive M4 monitoring SQLite migration v1.")

        if mon_ver < 2:
            # Non-destructive v2 migration: multi-backend runtime metadata (llama.cpp / transformers)
            reg_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(model_registry)").fetchall()
            }
            reg_additions = (
                ("runtime_backend", "TEXT NOT NULL DEFAULT 'transformers'"),
                ("quantization", "TEXT"),
                ("model_path", "TEXT"),
                ("model_sha256", "TEXT"),
                ("context_length", "INTEGER"),
                ("runtime_version", "TEXT"),
                ("model_status", "TEXT NOT NULL DEFAULT 'stable'"),
            )
            for col_name, col_ddl in reg_additions:
                if col_name not in reg_cols:
                    conn.execute(
                        f"ALTER TABLE model_registry ADD COLUMN {col_name} {col_ddl}"
                    )

            log_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(inference_logs)").fetchall()
            }
            log_additions = (
                ("runtime_backend", "TEXT NOT NULL DEFAULT 'transformers'"),
                ("runtime_version", "TEXT"),
                ("model_sha256", "TEXT"),
            )
            for col_name, col_ddl in log_additions:
                if col_name not in log_cols:
                    conn.execute(
                        f"ALTER TABLE inference_logs ADD COLUMN {col_name} {col_ddl}"
                    )

            conn.execute(
                "INSERT INTO monitoring_schema_migrations (version, applied_at) VALUES (?, ?)",
                (2, utc_now_iso()),
            )
            logger.info(
                "Applied non-destructive monitoring SQLite migration v2 (multi-backend metadata)."
            )

    @staticmethod
    def _apply_migration_v1(conn: sqlite3.Connection) -> None:
        """Schema v1: feedback_records, user_preferences, dataset_exports."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback_records (
                feedback_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                session_id TEXT NOT NULL,
                user_message TEXT NOT NULL,
                assistant_response TEXT NOT NULL,
                feedback_type TEXT NOT NULL
                    CHECK(feedback_type IN ('helpful', 'not_helpful', 'correction', 'learning_example')),
                preferred_response TEXT,
                rejected_response TEXT,
                preference_category TEXT NOT NULL DEFAULT 'general',
                explicit_training_consent INTEGER NOT NULL DEFAULT 0
                    CHECK(explicit_training_consent IN (0, 1)),
                training_approved INTEGER NOT NULL DEFAULT 0
                    CHECK(training_approved IN (0, 1)),
                exported_status TEXT NOT NULL DEFAULT 'not_exported'
                    CHECK(exported_status IN ('not_exported', 'exported', 'excluded')),
                interaction_hash TEXT NOT NULL,
                submission_hash TEXT NOT NULL UNIQUE
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_feedback_approval_export
            ON feedback_records (training_approved, explicit_training_consent, exported_status)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_feedback_interaction_hash
            ON feedback_records (interaction_hash)
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                preference_id TEXT PRIMARY KEY,
                preference_category TEXT NOT NULL UNIQUE,
                preference_value TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active_status INTEGER NOT NULL DEFAULT 1
                    CHECK(active_status IN (0, 1))
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dataset_exports (
                export_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                record_count INTEGER NOT NULL CHECK(record_count >= 0),
                dataset_hash TEXT NOT NULL,
                output_path TEXT NOT NULL,
                approval_status TEXT NOT NULL
                    CHECK(approval_status IN ('approved', 'cancelled', 'failed'))
            )
            """
        )

    def get_schema_version(self) -> int:
        """Return currently applied SQLite schema migration version."""
        with profile_transaction(self._db_path, None) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            return int(row["v"]) if row is not None else 0

    def get_monitoring_schema_version(self) -> int:
        """Return currently applied M4 monitoring migration version."""
        with profile_transaction(self._db_path, None) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM monitoring_schema_migrations"
            ).fetchone()
            return int(row["v"]) if row is not None else 0

    @staticmethod
    def _row_to_feedback(row: sqlite3.Row) -> FeedbackRecord:
        keys = set(row.keys())
        req_id = (
            str(row["request_id"])
            if "request_id" in keys and row["request_id"] is not None
            else None
        )
        mod_id = (
            str(row["model_id"])
            if "model_id" in keys and row["model_id"] is not None
            else None
        )
        return FeedbackRecord(
            feedback_id=str(row["feedback_id"]),
            timestamp=str(row["timestamp"]),
            session_id=str(row["session_id"]),
            user_message=str(row["user_message"]),
            assistant_response=str(row["assistant_response"]),
            feedback_type=str(row["feedback_type"]),
            preferred_response=(
                str(row["preferred_response"])
                if row["preferred_response"] is not None
                else None
            ),
            rejected_response=(
                str(row["rejected_response"])
                if row["rejected_response"] is not None
                else None
            ),
            preference_category=str(row["preference_category"]),
            explicit_training_consent=bool(row["explicit_training_consent"]),
            training_approved=bool(row["training_approved"]),
            exported_status=str(row["exported_status"]),
            request_id=req_id,
            model_id=mod_id,
        )

    @staticmethod
    def _row_to_preference(row: sqlite3.Row) -> UserPreferenceRecord:
        return UserPreferenceRecord(
            preference_id=str(row["preference_id"]),
            preference_category=str(row["preference_category"]),
            preference_value=str(row["preference_value"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            active_status=bool(row["active_status"]),
        )

    @staticmethod
    def _row_to_export(row: sqlite3.Row) -> DatasetExportRecord:
        return DatasetExportRecord(
            export_id=str(row["export_id"]),
            timestamp=str(row["timestamp"]),
            record_count=int(row["record_count"]),
            dataset_hash=str(row["dataset_hash"]),
            output_path=str(row["output_path"]),
            approval_status=str(row["approval_status"]),
        )

    # ------------------------------------------------------------------
    # Feedback records CRUD
    # ------------------------------------------------------------------

    def insert_feedback(
        self,
        *,
        session_id: str,
        user_message: str,
        assistant_response: str,
        feedback_type: FeedbackType | str,
        preferred_response: Optional[str] = None,
        rejected_response: Optional[str] = None,
        preference_category: PreferenceCategory | str = PreferenceCategory.GENERAL,
        explicit_training_consent: bool = False,
        training_approved: bool = False,
        exported_status: ExportStatus | str = ExportStatus.NOT_EXPORTED,
        feedback_id: Optional[str] = None,
        timestamp: Optional[str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """Insert a validated explicit feedback record into SQLite."""
        if not self._profiles.get(self._profile_context.require()).has_memory_space:
            raise ValidationError("Feedback dari obrolan yang tidak disimpan ikut tidak disimpan.")
        clean_session = (session_id or "").strip()
        clean_user = (user_message or "").strip()
        clean_assistant = (assistant_response or "").strip()
        if not clean_session:
            raise ValidationError("session_id must not be empty.")
        if not clean_user:
            raise ValidationError("user_message must not be empty.")
        if not clean_assistant:
            raise ValidationError("assistant_response must not be empty.")

        fb_type = (
            feedback_type.value
            if isinstance(feedback_type, FeedbackType)
            else str(feedback_type).strip().lower()
        )
        pref_cat = (
            preference_category.value
            if isinstance(preference_category, PreferenceCategory)
            else str(preference_category or "general").strip().lower()
        )
        if pref_cat not in VALID_PREFERENCE_CATEGORIES:
            raise ValidationError(
                f"Unsupported preference_category: {pref_cat!r}. "
                f"Allowed: {sorted(VALID_PREFERENCE_CATEGORIES)}"
            )

        exp_status = (
            exported_status.value
            if isinstance(exported_status, ExportStatus)
            else str(exported_status).strip().lower()
        )
        if exp_status not in VALID_EXPORT_STATUSES:
            raise ValidationError(f"Unsupported exported_status: {exp_status!r}")

        clean_preferred = (
            preferred_response.strip()
            if preferred_response is not None and preferred_response.strip()
            else None
        )
        clean_rejected = (
            rejected_response.strip()
            if rejected_response is not None and rejected_response.strip()
            else None
        )

        _validate_training_eligibility(
            feedback_type=fb_type,
            assistant_response=clean_assistant,
            preferred_response=clean_preferred,
            explicit_training_consent=bool(explicit_training_consent),
            training_approved=bool(training_approved),
        )

        rec_id = (feedback_id or "").strip() or str(uuid.uuid4())
        ts = (timestamp or "").strip() or utc_now_iso()
        clean_req_id = (request_id or "").strip() or None
        clean_model_id = (model_id or "").strip() or None
        inter_hash = compute_interaction_fingerprint(
            clean_session, clean_user, clean_assistant
        )
        sub_hash = compute_submission_fingerprint(
            clean_session, clean_user, clean_assistant, fb_type, clean_preferred
        )

        try:
            with self._transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO feedback_records (
                        profile_id, feedback_id,
                        timestamp,
                        session_id,
                        user_message,
                        assistant_response,
                        feedback_type,
                        preferred_response,
                        rejected_response,
                        preference_category,
                        explicit_training_consent,
                        training_approved,
                        exported_status,
                        interaction_hash,
                        submission_hash,
                        request_id,
                        model_id
                    ) VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec_id,
                        ts,
                        clean_session,
                        clean_user,
                        clean_assistant,
                        fb_type,
                        clean_preferred,
                        clean_rejected,
                        pref_cat,
                        1 if explicit_training_consent else 0,
                        1 if training_approved else 0,
                        exp_status,
                        inter_hash,
                        sub_hash,
                        clean_req_id,
                        clean_model_id,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateFeedbackError(
                "Feedback identik untuk interaksi ini sudah tersimpan."
            ) from exc

        logger.info(
            "Stored feedback record id=%s type=%s approved=%s",
            rec_id,
            fb_type,
            bool(training_approved),
        )
        record = self.get_feedback(rec_id)
        assert record is not None
        return record

    def get_feedback(self, feedback_id: str) -> Optional[FeedbackRecord]:
        """Retrieve a single feedback record by its primary key."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM feedback_records WHERE profile_id = active_profile() AND feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            return self._row_to_feedback(row) if row is not None else None

    def find_by_interaction(
        self,
        session_id: str,
        user_message: str,
        assistant_response: str,
    ) -> Optional[FeedbackRecord]:
        """Find the latest feedback record linked to an exact session turn."""
        inter_hash = compute_interaction_fingerprint(
            session_id, user_message, assistant_response
        )
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM feedback_records
                WHERE profile_id = active_profile() AND interaction_hash = ?
                ORDER BY timestamp DESC, rowid DESC
                LIMIT 1
                """,
                (inter_hash,),
            ).fetchone()
            return self._row_to_feedback(row) if row is not None else None

    def list_feedback(
        self,
        *,
        approved_only: bool = False,
        feedback_type: Optional[FeedbackType | str] = None,
        exported_status: Optional[ExportStatus | str] = None,
        limit: Optional[int] = None,
    ) -> list[FeedbackRecord]:
        """List stored feedback records with optional parameterized filters."""
        clauses: list[str] = ["profile_id = active_profile()"]
        params: list[object] = []

        if approved_only:
            clauses.append("training_approved = 1 AND explicit_training_consent = 1")

        if feedback_type is not None:
            fb_type = (
                feedback_type.value
                if isinstance(feedback_type, FeedbackType)
                else str(feedback_type).strip().lower()
            )
            clauses.append("feedback_type = ?")
            params.append(fb_type)

        if exported_status is not None:
            exp_status = (
                exported_status.value
                if isinstance(exported_status, ExportStatus)
                else str(exported_status).strip().lower()
            )
            clauses.append("exported_status = ?")
            params.append(exp_status)

        sql = "SELECT * FROM feedback_records WHERE " + " AND ".join(clauses)
        sql += " ORDER BY timestamp DESC, rowid DESC"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._transaction() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_feedback(r) for r in rows]

    def update_feedback(
        self,
        feedback_id: str,
        *,
        feedback_type: Optional[FeedbackType | str] = None,
        preferred_response: Optional[str] = None,
        clear_preferred_response: bool = False,
        rejected_response: Optional[str] = None,
        preference_category: Optional[PreferenceCategory | str] = None,
        explicit_training_consent: Optional[bool] = None,
        training_approved: Optional[bool] = None,
        exported_status: Optional[ExportStatus | str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """Update an existing feedback record while enforcing policy invariants."""
        existing = self.get_feedback(feedback_id)
        if existing is None:
            raise ValidationError(f"Feedback record not found: {feedback_id}")

        new_type = (
            feedback_type.value
            if isinstance(feedback_type, FeedbackType)
            else (
                str(feedback_type).strip().lower()
                if feedback_type is not None
                else existing.feedback_type
            )
        )
        if clear_preferred_response:
            new_preferred: Optional[str] = None
        elif preferred_response is not None:
            new_preferred = preferred_response.strip() or None
        else:
            new_preferred = existing.preferred_response

        new_rejected = (
            rejected_response.strip() or None
            if rejected_response is not None
            else existing.rejected_response
        )
        new_category = (
            preference_category.value
            if isinstance(preference_category, PreferenceCategory)
            else (
                str(preference_category).strip().lower()
                if preference_category is not None
                else existing.preference_category
            )
        )
        if new_category not in VALID_PREFERENCE_CATEGORIES:
            raise ValidationError(f"Unsupported preference_category: {new_category!r}")

        new_consent = (
            bool(explicit_training_consent)
            if explicit_training_consent is not None
            else existing.explicit_training_consent
        )
        new_approved = (
            bool(training_approved)
            if training_approved is not None
            else existing.training_approved
        )
        new_exported = (
            exported_status.value
            if isinstance(exported_status, ExportStatus)
            else (
                str(exported_status).strip().lower()
                if exported_status is not None
                else existing.exported_status
            )
        )
        if new_exported not in VALID_EXPORT_STATUSES:
            raise ValidationError(f"Unsupported exported_status: {new_exported!r}")

        _validate_training_eligibility(
            feedback_type=new_type,
            assistant_response=existing.assistant_response,
            preferred_response=new_preferred,
            explicit_training_consent=new_consent,
            training_approved=new_approved,
        )

        new_sub_hash = compute_submission_fingerprint(
            existing.session_id,
            existing.user_message,
            existing.assistant_response,
            new_type,
            new_preferred,
        )
        new_req_id = (
            request_id.strip() or None
            if request_id is not None
            else existing.request_id
        )
        new_model_id = (
            model_id.strip() or None
            if model_id is not None
            else existing.model_id
        )

        try:
            with self._transaction() as conn:
                conn.execute(
                    """
                    UPDATE feedback_records
                    SET feedback_type = ?,
                        preferred_response = ?,
                        rejected_response = ?,
                        preference_category = ?,
                        explicit_training_consent = ?,
                        training_approved = ?,
                        exported_status = ?,
                        submission_hash = ?,
                        request_id = ?,
                        model_id = ?
                    WHERE profile_id = active_profile() AND feedback_id = ?
                    """,
                    (
                        new_type,
                        new_preferred,
                        new_rejected,
                        new_category,
                        1 if new_consent else 0,
                        1 if new_approved else 0,
                        new_exported,
                        new_sub_hash,
                        new_req_id,
                        new_model_id,
                        feedback_id,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateFeedbackError(
                "Perubahan feedback bentrok dengan catatan identik yang sudah ada."
            ) from exc

        logger.info(
            "Updated feedback record id=%s type=%s approved=%s exported=%s",
            feedback_id,
            new_type,
            new_approved,
            new_exported,
        )
        updated = self.get_feedback(feedback_id)
        assert updated is not None
        return updated

    def mark_feedback_exported(self, feedback_ids: Sequence[str]) -> int:
        """Mark a batch of feedback IDs as exported in a single transaction."""
        ids = [str(fid).strip() for fid in feedback_ids if str(fid).strip()]
        if not ids:
            return 0
        placeholders = ", ".join("?" for _ in ids)
        with self._transaction() as conn:
            cur = conn.execute(
                f"UPDATE feedback_records SET exported_status = ? "
                f"WHERE profile_id = active_profile() AND feedback_id IN ({placeholders})",
                (ExportStatus.EXPORTED.value, *ids),
            )
            return int(cur.rowcount)

    def delete_feedback(self, feedback_id: str) -> bool:
        """Delete a single feedback record by ID."""
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM feedback_records WHERE profile_id = active_profile() AND feedback_id = ?",
                (feedback_id,),
            )
            deleted = cur.rowcount > 0
        if deleted:
            logger.info("Deleted feedback record id=%s", feedback_id)
        return deleted

    def delete_all_feedback(self) -> int:
        """Delete all stored personal feedback records in one atomic transaction."""
        with self._transaction() as conn:
            cur = conn.execute("DELETE FROM feedback_records WHERE profile_id = active_profile()")
            count = int(cur.rowcount)
        logger.info("Deleted all feedback records (count=%d)", count)
        return count

    # ------------------------------------------------------------------
    # Explicit user preference records CRUD
    # ------------------------------------------------------------------

    def upsert_preference(
        self,
        preference_category: PreferenceCategory | str,
        preference_value: str,
        *,
        active_status: bool = True,
    ) -> UserPreferenceRecord:
        """Insert or update an explicit user-confirmed preference setting."""
        cat = (
            preference_category.value
            if isinstance(preference_category, PreferenceCategory)
            else str(preference_category).strip().lower()
        )
        if cat not in VALID_PREFERENCE_CATEGORIES or cat == PreferenceCategory.GENERAL.value:
            allowed = sorted(
                c for c in VALID_PREFERENCE_CATEGORIES if c != PreferenceCategory.GENERAL.value
            )
            raise ValidationError(
                f"Unsupported preference_category: {cat!r}. Allowed: {allowed}"
            )

        clean_val = (preference_value or "").strip()
        if not clean_val:
            raise ValidationError("preference_value must not be empty.")

        now = utc_now_iso()
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM user_preferences "
                "WHERE profile_id = active_profile() AND preference_category = ?",
                (cat,),
            ).fetchone()
            if existing is not None:
                pref_id = str(existing["preference_id"])
                conn.execute(
                    """
                    UPDATE user_preferences
                    SET preference_value = ?,
                        updated_at = ?,
                        active_status = ?
                    WHERE profile_id = active_profile() AND preference_id = ?
                    """,
                    (clean_val, now, 1 if active_status else 0, pref_id),
                )
            else:
                pref_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO user_preferences (
                        profile_id, preference_id,
                        preference_category,
                        preference_value,
                        created_at,
                        updated_at,
                        active_status
                    ) VALUES (active_profile(), ?, ?, ?, ?, ?, ?)
                    """,
                    (pref_id, cat, clean_val, now, now, 1 if active_status else 0),
                )

            row = conn.execute(
                "SELECT * FROM user_preferences WHERE profile_id = active_profile() AND preference_id = ?",
                (pref_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_preference(row)

    def list_preferences(
        self, *, active_only: bool = False
    ) -> list[UserPreferenceRecord]:
        """List explicit user preferences."""
        sql = "SELECT * FROM user_preferences WHERE profile_id = active_profile()"
        if active_only:
            sql += " AND active_status = 1"
        sql += " ORDER BY preference_category ASC"
        with self._transaction() as conn:
            rows = conn.execute(sql).fetchall()
            return [self._row_to_preference(r) for r in rows]

    def delete_preference(self, preference_id: str) -> bool:
        """Delete a single user preference record."""
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM user_preferences WHERE profile_id = active_profile() AND preference_id = ?",
                (preference_id,),
            )
            return cur.rowcount > 0

    def delete_all_preferences(self) -> int:
        """Delete all saved user preferences."""
        with self._transaction() as conn:
            cur = conn.execute("DELETE FROM user_preferences WHERE profile_id = active_profile()")
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Dataset export history audit CRUD
    # ------------------------------------------------------------------

    def record_export(
        self,
        *,
        record_count: int,
        dataset_hash: str,
        output_path: str | Path,
        approval_status: str = "approved",
        export_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> DatasetExportRecord:
        """Insert a dataset export audit entry."""
        if record_count < 0:
            raise ValidationError("record_count must be >= 0.")
        clean_hash = (dataset_hash or "").strip()
        clean_path = str(output_path or "").strip()
        status = (approval_status or "").strip().lower()
        if not clean_hash:
            raise ValidationError("dataset_hash must not be empty.")
        if not clean_path:
            raise ValidationError("output_path must not be empty.")
        if status not in VALID_EXPORT_APPROVAL_STATUSES:
            raise ValidationError(f"Unsupported approval_status: {status!r}")

        exp_id = (export_id or "").strip() or str(uuid.uuid4())
        ts = (timestamp or "").strip() or utc_now_iso()

        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO dataset_exports (
                    profile_id, export_id,
                    timestamp,
                    record_count,
                    dataset_hash,
                    output_path,
                    approval_status
                ) VALUES (active_profile(), ?, ?, ?, ?, ?, ?)
                """,
                (exp_id, ts, int(record_count), clean_hash, clean_path, status),
            )
            row = conn.execute(
                "SELECT * FROM dataset_exports WHERE profile_id = active_profile() AND export_id = ?",
                (exp_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_export(row)

    def list_exports(self) -> list[DatasetExportRecord]:
        """Return export history ordered newest first."""
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM dataset_exports WHERE profile_id = active_profile() "
                "ORDER BY timestamp DESC, rowid DESC"
            ).fetchall()
            return [self._row_to_export(r) for r in rows]

    def delete_all_personal_data(self) -> dict[str, int]:
        """Wipe the active profile's feedback, preferences, and export history atomically."""
        with self._transaction() as conn:
            fb_deleted, pref_deleted, exp_deleted = (
                int(conn.execute(f"DELETE FROM {table} WHERE profile_id = active_profile()").rowcount)
                for table in ("feedback_records", "user_preferences", "dataset_exports")
            )
        logger.info(
            "Wiped all local experience data (feedback=%d, preferences=%d, exports=%d)",
            fb_deleted,
            pref_deleted,
            exp_deleted,
        )
        return {
            "feedback_records": fb_deleted,
            "user_preferences": pref_deleted,
            "dataset_exports": exp_deleted,
        }
