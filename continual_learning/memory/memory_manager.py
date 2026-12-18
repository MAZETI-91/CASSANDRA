"""Unified SQLite Personal Memory Manager and non-destructive M4.2 migration.

Uses CASSANDRA's existing ``data/cassandra.db`` database and ``experience_store.py``
conventions (WAL mode, parameterized SQL, explicit transactions with rollback,
and versioned non-destructive migrations). Never modifies or deletes M3/M4 tables.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from continual_learning.experience_store import DEFAULT_DB_PATH, utc_now_iso
from continual_learning.memory.memory_policy import (
    VALID_MEMORY_CATEGORIES,
    VALID_MEMORY_STATUSES,
    MemoryCategory,
    MemoryPolicy,
    MemoryStatus,
    PrivacyClass,
)
from continual_learning.user_profiles import (
    ActiveSpeaker,
    ProfileContext,
    UserProfile,
    UserProfileStore,
    add_person_columns,
    add_social_schema,
    ensure_profile_schema,
    profile_transaction,
    upgrade_memory_items_experience_schema,
)

logger = logging.getLogger(__name__)

CURRENT_MEMORY_SCHEMA_VERSION = 11

VALID_WRITE_EVENT_STATES: frozenset[str] = frozenset(
    {
        "received",
        "extracting",
        "policy_checked",
        "saving",
        "committed",
        "extraction_failed",
        "policy_rejected",
        "persistence_failed",
        "cancelled",
    }
)

_WS_RE = re.compile(r"\s+")

# Setting keys persisted in memory_settings table
SETTING_AUTO_MEMORY_ENABLED = "auto_memory_enabled"
SETTING_TEMP_EXPIRY_DAYS = "temp_memory_expiry_days"
SETTING_ADAPTIVE_GREETING_ENABLED = "adaptive_greeting_enabled"
SETTING_GREETING_COOLDOWN_MINUTES = "greeting_cooldown_minutes"
SETTING_LAST_GREETING_AT = "last_greeting_at"
SETTING_LAST_GREETING_MODE = "last_greeting_mode"
SETTING_LAST_GREETING_TEXT = "last_greeting_text"

REASON_MEMORY_DISABLED = "profile_memory_disabled"


_SELECT_OWN_MEMORY = (
    "SELECT * FROM memory_items WHERE profile_id = active_profile() AND memory_id = ?"
)


class MemoryStoreError(RuntimeError):
    """Base error for Personal Memory persistence operations."""


class MemoryPolicyRejectedError(MemoryStoreError, ValueError):
    """Raised when a memory write violates MemoryPolicy."""

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code
        self.detail = detail


@dataclass(frozen=True)
class MemoryItem:
    """Persisted personal memory record in SQLite."""

    memory_id: str
    category: str
    memory_key: str
    memory_value: str
    source_request_id: Optional[str]
    confidence: float
    importance: float
    created_at: str
    updated_at: str
    last_accessed_at: Optional[str]
    expires_at: Optional[str]
    status: str
    extraction_method: str
    privacy_class: str
    attribution: Optional[str] = None  # StatementAttribution as JSON; None before M5.6
    detail: Optional[str] = None  # Optional grounded detail/qualifier (schema v11+)


@dataclass(frozen=True)
class MemoryCandidate:
    """Structured candidate produced by MemoryExtractor before policy & storage."""

    category: str
    memory_key: str
    memory_value: str
    confidence: float
    importance: float = 0.5
    source_request_id: Optional[str] = None
    expires_at: Optional[str] = None
    extraction_method: str = "rule_structured"
    source_utterance: Optional[str] = None
    attribution: Optional[str] = None
    detail: Optional[str] = None


@dataclass(frozen=True)
class MemoryHistoryEntry:
    """Local audit history entry for memory creation/updates/deletions."""

    history_id: str
    memory_id: str
    action: str
    old_value: Optional[str]
    new_value: Optional[str]
    old_status: Optional[str]
    new_status: Optional[str]
    source_request_id: Optional[str]
    reason: str
    timestamp: str


@dataclass(frozen=True)
class MemorySaveOutcome:
    """Result of attempting to persist a single MemoryCandidate."""

    action: str  # 'created', 'updated', 'duplicate', 'rejected_policy', 'rejected_low_confidence', 'failed'
    memory: Optional[MemoryItem] = None
    superseded_memory_id: Optional[str] = None
    reason_code: str = ""
    reason_detail: str = ""


@dataclass(frozen=True)
class MemoryBatchItemResult:
    """Actual per-item persistence outcome inside a batch save transaction."""

    category: str
    memory_key: str
    memory_value: str
    detail: Optional[str]
    action: str  # 'created', 'updated', 'duplicate', 'rejected_policy', 'rejected_low_confidence', 'failed'
    memory: Optional[MemoryItem] = None
    superseded_memory_id: Optional[str] = None
    reason_code: str = ""
    reason_detail: str = ""

    def to_save_outcome(self) -> MemorySaveOutcome:
        return MemorySaveOutcome(
            action=self.action,
            memory=self.memory,
            superseded_memory_id=self.superseded_memory_id,
            reason_code=self.reason_code,
            reason_detail=self.reason_detail,
        )


@dataclass(frozen=True)
class MemoryBatchSaveResult:
    """Verifiable aggregate outcome of a transactional batch memory save."""

    status: str  # 'success', 'partial_success', 'duplicate_only', 'failed', 'empty'
    created_count: int = 0
    updated_count: int = 0
    duplicate_count: int = 0
    rejected_count: int = 0
    failed_count: int = 0
    items: tuple[MemoryBatchItemResult, ...] = ()

    @property
    def persisted_items(self) -> tuple[MemoryBatchItemResult, ...]:
        return tuple(i for i in self.items if i.action in ("created", "updated"))

    @property
    def verified_stored_items(self) -> tuple[MemoryBatchItemResult, ...]:
        return tuple(
            i for i in self.items if i.action in ("created", "updated", "duplicate") and i.memory is not None
        )

    @property
    def failed_or_rejected_items(self) -> tuple[MemoryBatchItemResult, ...]:
        return tuple(
            i
            for i in self.items
            if i.action in ("failed", "rejected_policy", "rejected_low_confidence")
        )

    @property
    def total_failed_or_rejected(self) -> int:
        return self.failed_count + self.rejected_count

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "created_count": self.created_count,
            "updated_count": self.updated_count,
            "duplicate_count": self.duplicate_count,
            "rejected_count": self.rejected_count,
            "failed_count": self.failed_count,
            "items": [
                {
                    "category": i.category,
                    "key": i.memory_key,
                    "value": i.memory_value,
                    "detail": i.detail,
                    "action": i.action,
                    "memory_id": i.memory.memory_id if i.memory else None,
                    "reason_code": i.reason_code,
                    "reason_detail": i.reason_detail,
                }
                for i in self.items
            ],
            "failures": [
                {
                    "category": i.category,
                    "key": i.memory_key,
                    "value": i.memory_value,
                    "action": i.action,
                    "reason_code": i.reason_code,
                    "reason_detail": i.reason_detail,
                }
                for i in self.failed_or_rejected_items
            ],
        }


@dataclass(frozen=True)
class ConversationSummary:
    """Bounded local conversation summary (non-clinical, privacy-filtered)."""

    summary_id: str
    session_id: str
    summary_text: str
    topics: tuple[str, ...]
    turn_count: int
    created_at: str
    updated_at: str


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip()).lower()


def compute_memory_content_hash(category: str, memory_key: str, memory_value: str) -> str:
    payload = f"{_norm(category)}||{_norm(memory_key)}||{_norm(memory_value)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_iso_utc(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not ts or not ts.strip():
        return None
    try:
        dt = datetime.fromisoformat(ts.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def sqlite_supports_fts5(conn: sqlite3.Connection) -> bool:
    """Return True if the active SQLite build supports FTS5 virtual tables."""
    try:
        opts = [str(r[0]) for r in conn.execute("PRAGMA compile_options").fetchall()]
        return any("FTS5" in o.upper() for o in opts)
    except sqlite3.Error:
        return False


def verify_database_integrity(db_path: Path | str) -> tuple[bool, str]:
    """Run SQLite PRAGMA integrity_check and return ``(ok, detail)``."""
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        rows = conn.execute("PRAGMA integrity_check;").fetchall()
        vals = [str(r[0]) for r in rows] if rows else ["unknown"]
        ok = len(vals) == 1 and vals[0].strip().lower() == "ok"
        return ok, "; ".join(vals[:5])
    except sqlite3.Error as exc:
        return False, str(exc)
    finally:
        conn.close()


def create_verified_db_backup(
    db_path: Path | str,
    *,
    tag: str = f"pre_v{CURRENT_MEMORY_SCHEMA_VERSION}",
    backup_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Create a consistent SQLite backup via the online backup API and verify integrity."""
    src = Path(db_path)
    if not src.is_file() or src.stat().st_size == 0:
        return None
    target_dir = backup_dir or (src.parent / "backups")
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    dst = target_dir / f"{src.stem}_{tag}_{stamp}.db"

    src_conn = sqlite3.connect(str(src), timeout=10.0)
    dst_conn = sqlite3.connect(str(dst), timeout=10.0)
    try:
        src_conn.backup(dst_conn)
        dst_conn.commit()
    finally:
        dst_conn.close()
        src_conn.close()

    ok, detail = verify_database_integrity(dst)
    if not ok:
        try:
            dst.unlink(missing_ok=True)
        except OSError:
            pass
        raise MemoryStoreError(
            f"Backup database sebelum migrasi gagal verifikasi integritas: {detail}"
        )
    logger.info("Verified pre-migration SQLite backup created at %s", dst.name)
    return dst


def needs_upgrade_backup(db_path: Path | str) -> bool:
    """Return True when an existing non-empty DB is below CURRENT_MEMORY_SCHEMA_VERSION."""
    path = Path(db_path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    conn = sqlite3.connect(str(path), timeout=10.0)
    try:
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_schema_migrations'"
        ).fetchone()
        if tbl is None:
            # Existing pre-memory DB (e.g. M3/M4 DB) about to receive memory tables
            return True
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM memory_schema_migrations"
        ).fetchone()
        return (int(row[0]) if row is not None else 0) < CURRENT_MEMORY_SCHEMA_VERSION
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def backup_before_migration(db_path: Path | str) -> Optional[Path]:
    """Create a verified backup if opening ``db_path`` is about to migrate it.

    Every store that runs ``apply_memory_migrations`` must call this first, because
    whichever store opens the database first is the one that migrates it.
    """
    return create_verified_db_backup(db_path) if needs_upgrade_backup(db_path) else None


def apply_memory_migrations(conn: sqlite3.Connection) -> bool:
    """Apply non-destructive M4.2 (v1) & M5.2 Longitudinal Memory (v2) SQLite migrations.

    Returns True if FTS5 tables are active, False if running in fallback mode.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
        """
    )
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) AS v FROM memory_schema_migrations"
    ).fetchone()
    mem_ver = int(row[0]) if row is not None else 0

    fts5_supported = sqlite_supports_fts5(conn)
    fts5_ready = False

    if mem_ver < 1:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_items (
                memory_id TEXT PRIMARY KEY,
                category TEXT NOT NULL
                    CHECK(category IN (
                        'profile', 'education', 'experience', 'work', 'project',
                        'goal', 'preference', 'routine', 'temporary_context'
                    )),
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                source_request_id TEXT,
                confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                importance REAL NOT NULL DEFAULT 0.5 CHECK(importance >= 0.0 AND importance <= 1.0),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_accessed_at TEXT,
                expires_at TEXT,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'archived', 'expired', 'deleted', 'superseded')),
                extraction_method TEXT NOT NULL DEFAULT 'rule_structured',
                privacy_class TEXT NOT NULL DEFAULT 'personal_local'
                    CHECK(privacy_class IN ('personal_local', 'ephemeral_local', 'user_edited_local')),
                content_hash TEXT NOT NULL,
                detail TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_items_category ON memory_items (category)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_items_status ON memory_items (status)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_items_updated_at ON memory_items (updated_at)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_items_expires_at ON memory_items (expires_at)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_items_memory_key ON memory_items (memory_key)"
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memory_items_cat_key_status
            ON memory_items (category, memory_key, status)
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_history (
                history_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                action TEXT NOT NULL,
                old_value TEXT,
                new_value TEXT,
                old_status TEXT,
                new_status TEXT,
                source_request_id TEXT,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_history_memory_id ON memory_history (memory_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_history_timestamp ON memory_history (timestamp)"
        )

        # Metadata-only extraction telemetry (NEVER stores rejected sensitive text)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_extraction_events (
                event_id TEXT PRIMARY KEY,
                source_request_id TEXT,
                timestamp TEXT NOT NULL,
                extraction_method TEXT NOT NULL,
                status TEXT NOT NULL,
                candidates_found INTEGER NOT NULL DEFAULT 0,
                saved_count INTEGER NOT NULL DEFAULT 0,
                updated_count INTEGER NOT NULL DEFAULT 0,
                duplicate_count INTEGER NOT NULL DEFAULT 0,
                rejected_policy_count INTEGER NOT NULL DEFAULT 0,
                rejected_low_confidence_count INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                error_type TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memory_extraction_events_ts
            ON memory_extraction_events (timestamp)
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                summary_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                topics_json TEXT NOT NULL DEFAULT '[]',
                turn_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_conversation_summaries_session
            ON conversation_summaries (session_id, updated_at)
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_access_logs (
                access_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                request_id TEXT,
                access_type TEXT NOT NULL,
                relevance_score REAL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memory_access_logs_memory_ts
            ON memory_access_logs (memory_id, timestamp)
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_settings (
                setting_key TEXT PRIMARY KEY,
                setting_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        if fts5_supported:
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memory_items_fts
                    USING fts5(
                        memory_id UNINDEXED,
                        category,
                        memory_key,
                        memory_value,
                        tokenize='unicode61 remove_diacritics 2'
                    )
                    """
                )
                fts5_ready = True
            except sqlite3.OperationalError as exc:
                logger.warning("FTS5 virtual table unavailable; using fallback queries: %s", exc)
                fts5_ready = False

        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (1, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive M4.2 Personal Memory SQLite migration v1 (fts5=%s).",
            fts5_ready,
        )
    else:
        row_fts = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_items_fts'"
        ).fetchone()
        fts5_ready = row_fts is not None

    if mem_ver < 2:
        # M5.2 Longitudinal Personal Memory tables (strictly additive, non-destructive)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_people (
                person_id TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL,
                aliases_json TEXT NOT NULL DEFAULT '[]',
                relationship_to_user TEXT NOT NULL DEFAULT 'acquaintance',
                relationship_status TEXT NOT NULL DEFAULT 'active',
                relationship_history_json TEXT NOT NULL DEFAULT '[]',
                relevant_context_json TEXT NOT NULL DEFAULT '[]',
                disambiguator TEXT,
                first_mentioned_at TEXT NOT NULL,
                last_mentioned_at TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.80 CHECK(confidence >= 0.0 AND confidence <= 1.0),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'archived', 'merged', 'deleted')),
                merged_into_person_id TEXT,
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_people_name ON memory_people (canonical_name)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_people_rel_status ON memory_people (relationship_to_user, status)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_episodes (
                episode_id TEXT PRIMARY KEY,
                occurred_date TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT 'general',
                summary TEXT NOT NULL,
                user_stated_feelings TEXT,
                user_intent TEXT,
                unresolved_context TEXT,
                importance TEXT NOT NULL DEFAULT 'medium'
                    CHECK(importance IN ('low', 'medium', 'high')),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'resolved', 'archived', 'deleted')),
                source_request_id TEXT,
                confidence REAL NOT NULL DEFAULT 0.80 CHECK(confidence >= 0.0 AND confidence <= 1.0),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_episodes_date ON memory_episodes (occurred_date)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_episodes_topic_status ON memory_episodes (topic, status)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_episode_people (
                episode_id TEXT NOT NULL,
                person_id TEXT NOT NULL,
                role_in_episode TEXT NOT NULL DEFAULT 'mentioned',
                PRIMARY KEY (episode_id, person_id),
                FOREIGN KEY (episode_id) REFERENCES memory_episodes(episode_id) ON DELETE CASCADE,
                FOREIGN KEY (person_id) REFERENCES memory_people(person_id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_ep_people_person ON memory_episode_people (person_id)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_threads (
                thread_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL DEFAULT 'general',
                title TEXT NOT NULL,
                people_ids_json TEXT NOT NULL DEFAULT '[]',
                last_known_context TEXT NOT NULL,
                already_explained_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'ongoing'
                    CHECK(status IN ('ongoing', 'resolved', 'historical', 'archived', 'deleted')),
                user_preference_mode TEXT NOT NULL DEFAULT 'unspecified',
                sensitive_for_greeting INTEGER NOT NULL DEFAULT 0,
                first_discussed_at TEXT NOT NULL,
                last_discussed_at TEXT NOT NULL,
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_threads_status_last ON memory_threads (status, last_discussed_at)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_sensitive_records (
                record_id TEXT PRIMARY KEY,
                record_type TEXT NOT NULL
                    CHECK(record_type IN ('home_address', 'precise_location', 'phone_number', 'personal_note')),
                label TEXT NOT NULL,
                encrypted_value TEXT NOT NULL,
                encryption_scheme TEXT NOT NULL DEFAULT 'windows_dpapi_v1',
                explicit_user_request INTEGER NOT NULL DEFAULT 1,
                source_request_id TEXT,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'deleted')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_sensitive_type_status ON memory_sensitive_records (record_type, status)"
        )

        if fts5_supported:
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memory_longitudinal_fts
                    USING fts5(
                        entity_id UNINDEXED,
                        entity_type UNINDEXED,
                        title,
                        body,
                        tokenize='unicode61 remove_diacritics 2'
                    )
                    """
                )
            except sqlite3.OperationalError as exc:
                logger.warning("Longitudinal FTS5 virtual table unavailable: %s", exc)

        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (2, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive M5.2 Longitudinal Personal Memory SQLite migration v2."
        )

    if mem_ver < 3:
        existing_ep_cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(memory_episodes)").fetchall()
        }
        v3_episode_columns: tuple[tuple[str, str], ...] = (
            ("extraction_provenance", "TEXT NOT NULL DEFAULT 'automatic'"),
            ("requested_continuation", "TEXT"),
            ("linked_thread_id", "TEXT"),
            ("persistence_status", "TEXT NOT NULL DEFAULT 'committed'"),
            ("idempotency_key", "TEXT"),
            ("resolution_state", "TEXT NOT NULL DEFAULT 'active'"),
        )
        for col_name, col_ddl in v3_episode_columns:
            if col_name not in existing_ep_cols:
                conn.execute(f"ALTER TABLE memory_episodes ADD COLUMN {col_name} {col_ddl}")

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_episodes_idem ON memory_episodes (idempotency_key)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_episodes_thread ON memory_episodes (linked_thread_id)"
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_write_events (
                event_id TEXT PRIMARY KEY,
                source_request_id TEXT,
                intent_type TEXT NOT NULL DEFAULT 'automatic_extraction',
                target_type TEXT NOT NULL DEFAULT 'episode',
                target_id TEXT,
                topic TEXT,
                state TEXT NOT NULL
                    CHECK(state IN (
                        'received', 'extracting', 'policy_checked', 'saving',
                        'committed', 'extraction_failed', 'policy_rejected',
                        'persistence_failed', 'cancelled'
                    )),
                state_history_json TEXT NOT NULL DEFAULT '[]',
                reason_code TEXT,
                reason_detail TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_write_events_updated ON memory_write_events (updated_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_write_events_state ON memory_write_events (state)"
        )
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (3, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive M5.3.2 Episodic Reliability & Write-State Audit SQLite migration v3."
        )

    if mem_ver < 4:
        existing_ep_cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(memory_episodes)").fetchall()
        }
        v4_episode_columns: tuple[tuple[str, str], ...] = (
            ("background_context", "TEXT"),
            ("key_facts_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("chronology_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("user_perspective", "TEXT"),
            ("user_concerns", "TEXT"),
            ("already_discussed_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("latest_development", "TEXT"),
            ("uncertainty_notes", "TEXT"),
        )
        for col_name, col_ddl in v4_episode_columns:
            if col_name not in existing_ep_cols:
                conn.execute(f"ALTER TABLE memory_episodes ADD COLUMN {col_name} {col_ddl}")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_episode_revisions (
                revision_id TEXT PRIMARY KEY,
                episode_id TEXT NOT NULL,
                version_number INTEGER NOT NULL DEFAULT 1,
                change_type TEXT NOT NULL DEFAULT 'updated',
                previous_summary TEXT,
                new_summary TEXT NOT NULL,
                previous_latest_development TEXT,
                new_latest_development TEXT,
                reason TEXT,
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (episode_id) REFERENCES memory_episodes(episode_id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_ep_revisions_ep ON memory_episode_revisions (episode_id, version_number DESC)"
        )
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (4, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive M5.3.4 Narrative Continuity & Episode Revisions SQLite migration v4."
        )

    if mem_ver < 5:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interaction_rules (
                rule_id TEXT PRIMARY KEY,
                rule_type TEXT NOT NULL DEFAULT 'fixed_response'
                    CHECK(rule_type IN ('fixed_response')),
                trigger_text TEXT NOT NULL,
                normalized_trigger TEXT NOT NULL,
                response_text TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'exact_normalized'
                    CHECK(match_mode IN ('exact_normalized', 'exact_case_insensitive', 'exact')),
                normalize_punctuation INTEGER NOT NULL DEFAULT 1,
                enabled INTEGER NOT NULL DEFAULT 1,
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_interaction_rules_norm ON interaction_rules (normalized_trigger, enabled)"
        )
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (5, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive M5.3.4-patch Persistent Interaction Rules SQLite migration v5."
        )

    if mem_ver < 6:
        # Upgrade interaction_rules non-destructively to full M5.3.4 schema:
        # rule_type ('phrase_response', 'fixed_response', 'address_preference', 'style_preference'),
        # trigger_mode, action_type, priority, scope, source_provenance, last_triggered_at, trigger_count.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interaction_rules_v6 (
                rule_id TEXT PRIMARY KEY,
                user_scope TEXT NOT NULL DEFAULT 'default',
                rule_type TEXT NOT NULL DEFAULT 'phrase_response'
                    CHECK(rule_type IN ('phrase_response', 'fixed_response', 'address_preference', 'style_preference')),
                trigger_text TEXT NOT NULL,
                normalized_trigger TEXT NOT NULL,
                trigger_mode TEXT NOT NULL DEFAULT 'exact'
                    CHECK(trigger_mode IN ('exact', 'exact_normalized', 'exact_case_insensitive')),
                action_type TEXT NOT NULL DEFAULT 'fixed_response'
                    CHECK(action_type IN ('fixed_response', 'behavior_instruction')),
                response_text TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'exact_normalized'
                    CHECK(match_mode IN ('exact_normalized', 'exact_case_insensitive', 'exact')),
                normalize_punctuation INTEGER NOT NULL DEFAULT 1,
                enabled INTEGER NOT NULL DEFAULT 1,
                priority INTEGER NOT NULL DEFAULT 100,
                scope TEXT NOT NULL DEFAULT 'global',
                source_provenance TEXT NOT NULL DEFAULT 'explicit_user_instruction',
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_triggered_at TEXT,
                trigger_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        old_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='interaction_rules'"
        ).fetchone()
        if old_exists is not None:
            conn.execute(
                """
                INSERT OR IGNORE INTO interaction_rules_v6 (
                    rule_id, rule_type, trigger_text, normalized_trigger,
                    response_text, match_mode, normalize_punctuation, enabled,
                    source_request_id, created_at, updated_at
                )
                SELECT
                    rule_id,
                    CASE WHEN rule_type = 'fixed_response' THEN 'phrase_response' ELSE rule_type END,
                    trigger_text, normalized_trigger,
                    response_text, match_mode, normalize_punctuation, enabled,
                    source_request_id, created_at, updated_at
                FROM interaction_rules
                """
            )
            conn.execute("DROP TABLE interaction_rules")
        conn.execute("ALTER TABLE interaction_rules_v6 RENAME TO interaction_rules")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_interaction_rules_norm ON interaction_rules (normalized_trigger, enabled, priority DESC)"
        )
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (6, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive M5.3.4 Full Persistent Interaction Rules SQLite migration v6."
        )

    if mem_ver < 7:
        # Non-destructive Person Entity Resolution & Alias Grounding columns on memory_people:
        # preferred_reference, alias_provenance_json, merge_snapshot_json (reversible unmerge).
        existing_people_cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(memory_people)").fetchall()
        }
        v7_people_cols = (
            ("preferred_reference", "TEXT"),
            ("alias_provenance_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("merge_snapshot_json", "TEXT"),
        )
        for col_name, col_def in v7_people_cols:
            if col_name not in existing_people_cols:
                conn.execute(f"ALTER TABLE memory_people ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (7, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive Person Entity Resolution SQLite migration v7."
        )

    # Runs on every open: feedback and memory tables may be created by different stores.
    ensure_profile_schema(conn)
    if mem_ver < 8:
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (8, utc_now_iso()),
        )
        logger.info("Applied non-destructive M5.5 profile ownership SQLite migration v8.")
    if mem_ver < 9:
        add_person_columns(conn)
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (9, utc_now_iso()),
        )
        logger.info("Applied additive M5.6 attribution SQLite migration v9.")
    if mem_ver < 10:
        add_social_schema(conn)
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (10, utc_now_iso()),
        )
        logger.info("Applied additive M5.6.2 social memory SQLite migration v10.")

    if mem_ver < 11:
        upgrade_memory_items_experience_schema(conn)
        conn.execute(
            "INSERT INTO memory_schema_migrations (version, applied_at) VALUES (?, ?)",
            (11, utc_now_iso()),
        )
        logger.info(
            "Applied non-destructive v11 migration (experience category & detail column on memory_items)."
        )

    return fts5_ready


class MemoryManager:
    """Local-first personal memory store backed by ``data/cassandra.db``."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        policy: Optional[MemoryPolicy] = None,
        default_temp_expiry_days: int = 7,
        auto_memory_enabled_default: bool = True,
        adaptive_greeting_enabled_default: bool = True,
        greeting_cooldown_minutes_default: int = 180,
        profile_context: Optional[ProfileContext] = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._policy = policy or MemoryPolicy()
        self._default_temp_expiry_days = max(1, int(default_temp_expiry_days))
        self._auto_memory_default = bool(auto_memory_enabled_default)
        self._adaptive_greeting_default = bool(adaptive_greeting_enabled_default)
        self._greeting_cooldown_default = max(0, int(greeting_cooldown_minutes_default))
        self._fts5_available = False
        self._last_migration_backup_path: Optional[Path] = None
        self._longitudinal: Optional[Any] = None
        self._interaction_rules: Optional[Any] = None
        self._interaction_rule_engine: Optional[Any] = None
        self._profiles = UserProfileStore(self._db_path)
        self._initialize()
        # Without an explicit context the store serves the owner, as it did before M5.5.
        self._profile_context = profile_context or ProfileContext(
            self._profiles.get_owner().profile_id
        )

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def policy(self) -> MemoryPolicy:
        return self._policy

    @property
    def fts5_available(self) -> bool:
        return self._fts5_available

    @property
    def last_migration_backup_path(self) -> Optional[Path]:
        return self._last_migration_backup_path

    @property
    def profiles(self) -> UserProfileStore:
        return self._profiles

    @property
    def profile_context(self) -> ProfileContext:
        return self._profile_context

    @property
    def active_profile(self) -> UserProfile:
        """Space that owns every read and write issued right now."""
        return self._profiles.get(self._profile_context.require())

    @property
    def active_speaker(self) -> ActiveSpeaker:
        """Who is talking. Callers that only picked a space speak as its own person."""
        speaker, profile = self._profile_context.speaker, self.active_profile
        if speaker is None:
            return ActiveSpeaker.of(profile)
        # People may give or correct their name after the conversation started
        return replace(speaker, name=ActiveSpeaker.of(profile).name) if speaker.has_record else speaker

    def rename_profile(
        self, profile_id: str, display_name: str, *, actor: UserProfile
    ) -> UserProfile:
        """Rename a profile and correct the calling name its memories already hold."""
        renamed = self._profiles.rename(profile_id, display_name, actor=actor)
        with self._profile_context.bound(profile_id):
            for item in self.list_memories(category=MemoryCategory.PROFILE.value, limit=40):
                if item.memory_key in ("profile.preferred_name", "profile.nickname") or (
                    item.memory_key == "profile.name" and len(item.memory_value.split()) == 1
                ):
                    self.update_memory(item.memory_id, memory_value=renamed.display_name)
        return renamed

    def persistence_allowed(self) -> bool:
        """False for guests and for profiles whose memory permission is off."""
        return self.active_profile.persists_memory

    def require_persistence(self) -> None:
        profile = self.active_profile
        if not profile.persists_memory:
            raise MemoryPolicyRejectedError(
                REASON_MEMORY_DISABLED,
                "Obrolan ini tidak disimpan."
                if not profile.has_memory_space
                else "Pemilik menonaktifkan memori untuk pembicara ini.",
            )

    @property
    def longitudinal(self) -> Any:
        """Return the attached LongitudinalMemoryStore sharing this SQLite database."""
        if self._longitudinal is None:
            from continual_learning.memory.longitudinal_memory import (
                LongitudinalMemoryStore,
            )

            self._longitudinal = LongitudinalMemoryStore(self)
        return self._longitudinal

    @property
    def interaction_rules(self) -> Any:
        """Return the attached InteractionRuleStore sharing this SQLite database."""
        if self._interaction_rules is None:
            from continual_learning.memory.interaction_rules import InteractionRuleStore

            self._interaction_rules = InteractionRuleStore(self)
        return self._interaction_rules

    @property
    def interaction_rule_engine(self) -> Any:
        """Return the shared InteractionRuleEngine bound to this SQLite database."""
        if self._interaction_rule_engine is None:
            from continual_learning.memory.interaction_rules import InteractionRuleEngine

            self._interaction_rule_engine = InteractionRuleEngine(self)
        return self._interaction_rule_engine

    def _transaction(self) -> Any:
        """Atomic transaction scoped to the active profile via ``active_profile()``."""
        return profile_transaction(self._db_path, self._profile_context)

    def _initialize(self) -> None:
        self._last_migration_backup_path = backup_before_migration(self._db_path)
        with profile_transaction(self._db_path, None) as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            self._fts5_available = apply_memory_migrations(conn)

    def _default_setting(self, key: str) -> Optional[str]:
        return {
            SETTING_AUTO_MEMORY_ENABLED: "true" if self._auto_memory_default else "false",
            SETTING_TEMP_EXPIRY_DAYS: str(self._default_temp_expiry_days),
            SETTING_ADAPTIVE_GREETING_ENABLED: (
                "true" if self._adaptive_greeting_default else "false"
            ),
            SETTING_GREETING_COOLDOWN_MINUTES: str(self._greeting_cooldown_default),
        }.get(key)

    def get_memory_schema_version(self) -> int:
        with profile_transaction(self._db_path, None) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM memory_schema_migrations"
            ).fetchone()
            return int(row["v"]) if row is not None else 0

    # ------------------------------------------------------------------
    # User-controlled settings (pause/resume, expiry, adaptive greeting)
    # ------------------------------------------------------------------

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT setting_value FROM memory_settings "
                "WHERE profile_id = active_profile() AND setting_key = ?",
                (key,),
            ).fetchone()
        if row is not None:
            return str(row["setting_value"])
        return default if default is not None else self._default_setting(key)

    def set_setting(self, key: str, value: str) -> None:
        if not self.active_profile.has_memory_space:
            raise MemoryPolicyRejectedError(
                REASON_MEMORY_DISABLED, "Pengaturan untuk obrolan ini tidak disimpan."
            )
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_settings (profile_id, setting_key, setting_value, updated_at)
                VALUES (active_profile(), ?, ?, ?)
                ON CONFLICT(profile_id, setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value,
                    updated_at = excluded.updated_at
                """,
                (key, str(value), utc_now_iso()),
            )

    def is_auto_memory_enabled(self) -> bool:
        """True when the user left it on and the profile is permitted to keep memory."""
        if not self.persistence_allowed():
            return False
        val = self.get_setting(SETTING_AUTO_MEMORY_ENABLED)
        return str(val).strip().lower() in ("1", "true", "yes", "on")

    def pause_auto_memory(self) -> None:
        """Pause automatic personal memory storage (user retains full control)."""
        self.set_setting(SETTING_AUTO_MEMORY_ENABLED, "false")
        logger.info("Automatic personal memory storage paused by user.")

    def resume_auto_memory(self) -> None:
        """Resume automatic personal memory storage."""
        self.set_setting(SETTING_AUTO_MEMORY_ENABLED, "true")
        logger.info("Automatic personal memory storage resumed by user.")

    def get_temp_expiry_days(self) -> int:
        raw = self.get_setting(SETTING_TEMP_EXPIRY_DAYS)
        try:
            return max(1, min(365, int(str(raw))))
        except (TypeError, ValueError):
            return self._default_temp_expiry_days

    def set_temp_expiry_days(self, days: int) -> int:
        clamped = max(1, min(365, int(days)))
        self.set_setting(SETTING_TEMP_EXPIRY_DAYS, str(clamped))
        return clamped

    def is_adaptive_greeting_enabled(self) -> bool:
        val = self.get_setting(SETTING_ADAPTIVE_GREETING_ENABLED)
        return str(val).strip().lower() in ("1", "true", "yes", "on")

    def set_adaptive_greeting_enabled(self, enabled: bool) -> None:
        self.set_setting(SETTING_ADAPTIVE_GREETING_ENABLED, "true" if enabled else "false")

    def get_greeting_cooldown_minutes(self) -> int:
        raw = self.get_setting(SETTING_GREETING_COOLDOWN_MINUTES)
        try:
            return max(0, min(10080, int(str(raw))))
        except (TypeError, ValueError):
            return self._greeting_cooldown_default

    def set_greeting_cooldown_minutes(self, minutes: int) -> int:
        clamped = max(0, min(10080, int(minutes)))
        self.set_setting(SETTING_GREETING_COOLDOWN_MINUTES, str(clamped))
        return clamped

    def get_last_greeting_info(self) -> tuple[Optional[str], Optional[str]]:
        return (
            self.get_setting(SETTING_LAST_GREETING_AT),
            self.get_setting(SETTING_LAST_GREETING_MODE),
        )

    def get_last_greeting_text(self) -> Optional[str]:
        return self.get_setting(SETTING_LAST_GREETING_TEXT)

    def record_greeting_shown(
        self,
        mode: str,
        timestamp: Optional[str] = None,
        message: Optional[str] = None,
    ) -> None:
        if not self.active_profile.has_memory_space:
            return
        ts = timestamp or utc_now_iso()
        self.set_setting(SETTING_LAST_GREETING_AT, ts)
        self.set_setting(SETTING_LAST_GREETING_MODE, mode)
        if message is not None and str(message).strip():
            self.set_setting(SETTING_LAST_GREETING_TEXT, str(message).strip()[:320])

    # ------------------------------------------------------------------
    # Internal helpers (row mapping, FTS5 sync, audit history)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        keys = row.keys()
        return MemoryItem(
            memory_id=str(row["memory_id"]),
            category=str(row["category"]),
            memory_key=str(row["memory_key"]),
            memory_value=str(row["memory_value"]),
            source_request_id=row["source_request_id"],
            confidence=float(row["confidence"]),
            importance=float(row["importance"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_accessed_at=row["last_accessed_at"],
            expires_at=row["expires_at"],
            status=str(row["status"]),
            extraction_method=str(row["extraction_method"]),
            privacy_class=str(row["privacy_class"]),
            attribution=row["attribution_json"] if "attribution_json" in keys else None,
            detail=row["detail"] if "detail" in keys else None,
        )

    def _fts_upsert(
        self,
        conn: sqlite3.Connection,
        memory_id: str,
        category: str,
        memory_key: str,
        memory_value: str,
        status: str,
        detail: Optional[str] = None,
    ) -> None:
        if not self._fts5_available:
            return
        try:
            conn.execute("DELETE FROM memory_items_fts WHERE memory_id = ?", (memory_id,))
            if status == MemoryStatus.ACTIVE.value:
                indexed_val = f"{memory_value} {detail}".strip() if detail else memory_value
                conn.execute(
                    """
                    INSERT INTO memory_items_fts (memory_id, category, memory_key, memory_value)
                    VALUES (?, ?, ?, ?)
                    """,
                    (memory_id, category, memory_key, indexed_val),
                )
        except sqlite3.Error as exc:
            logger.warning("FTS5 sync skipped (%s); falling back to structured query.", exc)
            self._fts5_available = False

    @staticmethod
    def _insert_history(
        conn: sqlite3.Connection,
        *,
        memory_id: str,
        action: str,
        old_value: Optional[str],
        new_value: Optional[str],
        old_status: Optional[str],
        new_status: Optional[str],
        source_request_id: Optional[str],
        reason: str,
        timestamp: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO memory_history (
                profile_id, history_id, memory_id, action, old_value, new_value,
                old_status, new_status, source_request_id, reason, timestamp
            )
            VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                memory_id,
                action,
                old_value,
                new_value,
                old_status,
                new_status,
                source_request_id,
                reason,
                timestamp,
            ),
        )

    # ------------------------------------------------------------------
    # Core memory CRUD, duplicate detection, conflict resolution, expiry
    # ------------------------------------------------------------------

    def _sync_profile_name(self, conn: sqlite3.Connection, memory_key: str, value: str) -> None:
        """Mirror the user's own calling name into their profile record."""
        if memory_key in ("profile.preferred_name", "profile.nickname"):
            only_if_unknown = False
        elif memory_key == "profile.name" and len(value.split()) == 1:
            only_if_unknown = True
        else:
            return
        self._profiles.sync_name_from_memory(
            conn, self._profile_context.require(), value, only_if_unknown=only_if_unknown
        )

    @staticmethod
    def _clean_detail(raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        cleaned = _WS_RE.sub(" ", str(raw).strip())[:240]
        return cleaned or None

    def _evaluate_candidate(
        self,
        candidate: MemoryCandidate,
        *,
        allow_user_manual_edit: bool = False,
        explicit_owner_authorization: bool = False,
    ) -> Any:
        decision = self._policy.evaluate(
            category=candidate.category,
            memory_key=candidate.memory_key,
            memory_value=candidate.memory_value,
            confidence=candidate.confidence,
            source_utterance=candidate.source_utterance,
            allow_user_manual_edit=allow_user_manual_edit,
            explicit_owner_authorization=explicit_owner_authorization,
        )
        if not decision.allowed:
            return decision
        detail_clean = self._clean_detail(candidate.detail)
        if detail_clean:
            violation = self._policy.contains_sensitive_or_prohibited_content(detail_clean)
            if violation is not None:
                from continual_learning.memory.memory_policy import PolicyDecision

                return PolicyDecision(
                    allowed=False,
                    reason_code=violation[0],
                    reason_detail=violation[1],
                )
        return decision

    def _save_validated_candidate_in_tx(
        self,
        conn: sqlite3.Connection,
        candidate: MemoryCandidate,
        *,
        privacy_class: str,
        allow_user_manual_edit: bool,
        now_dt: datetime,
        now_iso: str,
        default_temp_expiry_days: int,
        explicit_owner_authorization: bool = False,
    ) -> MemorySaveOutcome:
        category = candidate.category.strip().lower()
        memory_key = _norm(candidate.memory_key)
        memory_value = _WS_RE.sub(" ", candidate.memory_value.strip())
        detail_clean = self._clean_detail(candidate.detail)
        confidence = round(max(0.0, min(1.0, float(candidate.confidence))), 4)
        importance = round(max(0.0, min(1.0, float(candidate.importance))), 4)

        expires_at = candidate.expires_at
        if category == MemoryCategory.TEMPORARY_CONTEXT.value and not expires_at:
            expires_at = (now_dt + timedelta(days=default_temp_expiry_days)).isoformat(
                timespec="microseconds"
            )

        content_hash = compute_memory_content_hash(category, memory_key, memory_value)

        # 1. Exact duplicate check against active items
        dup_row = conn.execute(
            """
            SELECT * FROM memory_items
            WHERE profile_id = active_profile() AND status = 'active' AND content_hash = ?
            LIMIT 1
            """,
            (content_hash,),
        ).fetchone()
        if dup_row is not None:
            existing = self._row_to_item(dup_row)
            detail_added = bool(detail_clean and not existing.detail)
            if detail_added:
                conn.execute(
                    """
                    UPDATE memory_items
                    SET detail = ?, confidence = MAX(confidence, ?), updated_at = ?
                    WHERE profile_id = active_profile() AND memory_id = ?
                    """,
                    (detail_clean, confidence, now_iso, existing.memory_id),
                )
                self._fts_upsert(
                    conn,
                    existing.memory_id,
                    category,
                    memory_key,
                    memory_value,
                    MemoryStatus.ACTIVE.value,
                    detail=detail_clean,
                )
                self._insert_history(
                    conn,
                    memory_id=existing.memory_id,
                    action="enriched",
                    old_value=existing.memory_value,
                    new_value=f"{memory_value} ({detail_clean})",
                    old_status=existing.status,
                    new_status=MemoryStatus.ACTIVE.value,
                    source_request_id=candidate.source_request_id,
                    reason="Detail memori diperkaya tanpa duplikasi.",
                    timestamp=now_iso,
                )
                updated_row = conn.execute(_SELECT_OWN_MEMORY, (existing.memory_id,)).fetchone()
                return MemorySaveOutcome(
                    action="updated",
                    memory=self._row_to_item(updated_row),
                    superseded_memory_id=existing.memory_id,
                    reason_code="detail_enriched",
                    reason_detail="Detail memori diperkaya.",
                )
            if confidence > existing.confidence:
                conn.execute(
                    """
                    UPDATE memory_items
                    SET confidence = ?, updated_at = ?
                    WHERE profile_id = active_profile() AND memory_id = ?
                    """,
                    (confidence, now_iso, existing.memory_id),
                )
                updated_row = conn.execute(
                    _SELECT_OWN_MEMORY,
                    (existing.memory_id,),
                ).fetchone()
                existing = self._row_to_item(updated_row)
            if explicit_owner_authorization and existing.extraction_method != "explicit_user_save":
                conn.execute(
                    """
                    UPDATE memory_items
                    SET extraction_method = 'explicit_user_save', updated_at = ?
                    WHERE profile_id = active_profile() AND memory_id = ?
                    """,
                    (now_iso, existing.memory_id),
                )
                self._insert_history(
                    conn,
                    memory_id=existing.memory_id,
                    action="explicit_consent_confirmed",
                    old_value=existing.memory_value,
                    new_value=existing.memory_value,
                    old_status=existing.status,
                    new_status=existing.status,
                    source_request_id=candidate.source_request_id,
                    reason="Pemilik secara eksplisit mengonfirmasi penyimpanan fakta ini di memori lokal.",
                    timestamp=now_iso,
                )
                refreshed_dup = conn.execute(_SELECT_OWN_MEMORY, (existing.memory_id,)).fetchone()
                if refreshed_dup is not None:
                    existing = self._row_to_item(refreshed_dup)
            return MemorySaveOutcome(
                action="duplicate",
                memory=existing,
                reason_code="explicit_consent_verified_duplicate" if explicit_owner_authorization else "duplicate_skipped",
                reason_detail=(
                    "Fakta terkonfirmasi sudah tersimpan aman dengan persetujuan eksplisit pemilik."
                    if explicit_owner_authorization
                    else "Memori identik sudah tersimpan."
                ),
            )

        # 2. Conflict detection: active record with same (category, memory_key)
        conflict_row = conn.execute(
            """
            SELECT * FROM memory_items
            WHERE profile_id = active_profile() AND status = 'active' AND category = ? AND memory_key = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (category, memory_key),
        ).fetchone()

        if conflict_row is not None:
            old_item = self._row_to_item(conflict_row)
            # Guard: never overwrite a verified/high-confidence memory with a
            # materially lower-confidence automatic extraction candidate.
            if not allow_user_manual_edit and (
                (old_item.privacy_class == PrivacyClass.USER_EDITED_LOCAL.value and confidence < 0.90)
                or (old_item.confidence >= 0.85 and confidence < old_item.confidence - 0.12)
            ):
                return MemorySaveOutcome(
                    action="rejected_low_confidence",
                    memory=old_item,
                    reason_code="conflict_lower_confidence_protected",
                    reason_detail=(
                        "Memori terverifikasi dengan keyakinan tinggi tidak ditimpa "
                        "oleh kandidat berkeyakinan lebih rendah."
                    ),
                )
            effective_detail = detail_clean if detail_clean is not None else old_item.detail
            conn.execute(
                """
                UPDATE memory_items
                SET memory_value = ?,
                    detail = ?,
                    source_request_id = COALESCE(?, source_request_id),
                    confidence = ?,
                    importance = ?,
                    updated_at = ?,
                    expires_at = ?,
                    extraction_method = ?,
                    privacy_class = ?,
                    content_hash = ?,
                    attribution_json = ?
                WHERE profile_id = active_profile() AND memory_id = ?
                """,
                (
                    memory_value,
                    effective_detail,
                    candidate.source_request_id,
                    confidence,
                    max(importance, old_item.importance),
                    now_iso,
                    expires_at,
                    candidate.extraction_method,
                    privacy_class,
                    content_hash,
                    candidate.attribution,
                    old_item.memory_id,
                ),
            )
            self._fts_upsert(
                conn,
                old_item.memory_id,
                category,
                memory_key,
                memory_value,
                MemoryStatus.ACTIVE.value,
                detail=effective_detail,
            )
            self._insert_history(
                conn,
                memory_id=old_item.memory_id,
                action="conflict_updated",
                old_value=old_item.memory_value,
                new_value=memory_value,
                old_status=old_item.status,
                new_status=MemoryStatus.ACTIVE.value,
                source_request_id=candidate.source_request_id,
                reason="Pernyataan terbaru pengguna memperbarui fakta sebelumnya (riwayat tetap tersimpan).",
                timestamp=now_iso,
            )
            if expires_at is None:
                self._sync_profile_name(conn, memory_key, memory_value)
            refreshed = conn.execute(
                _SELECT_OWN_MEMORY,
                (old_item.memory_id,),
            ).fetchone()
            return MemorySaveOutcome(
                action="updated",
                memory=self._row_to_item(refreshed),
                superseded_memory_id=old_item.memory_id,
                reason_code="conflict_resolved_newer",
                reason_detail="Memori diperbarui dengan pernyataan terbaru.",
            )

        # 3. Insert new memory record
        memory_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO memory_items (
                profile_id, memory_id, category, memory_key, memory_value, detail,
                source_request_id, confidence, importance,
                created_at, updated_at, last_accessed_at, expires_at,
                status, extraction_method, privacy_class, content_hash, attribution_json
            )
            VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 'active', ?, ?, ?, ?)
            """,
            (
                memory_id,
                category,
                memory_key,
                memory_value,
                detail_clean,
                candidate.source_request_id,
                confidence,
                importance,
                now_iso,
                now_iso,
                expires_at,
                candidate.extraction_method,
                privacy_class,
                content_hash,
                candidate.attribution,
            ),
        )
        self._fts_upsert(
            conn,
            memory_id,
            category,
            memory_key,
            memory_value,
            MemoryStatus.ACTIVE.value,
            detail=detail_clean,
        )
        self._insert_history(
            conn,
            memory_id=memory_id,
            action="created",
            old_value=None,
            new_value=memory_value,
            old_status=None,
            new_status=MemoryStatus.ACTIVE.value,
            source_request_id=candidate.source_request_id,
            reason=f"Disimpan ({candidate.extraction_method}).",
            timestamp=now_iso,
        )
        if expires_at is None:
            self._sync_profile_name(conn, memory_key, memory_value)
        inserted = conn.execute(
            _SELECT_OWN_MEMORY,
            (memory_id,),
        ).fetchone()
        return MemorySaveOutcome(
            action="created",
            memory=self._row_to_item(inserted),
            reason_code="created",
            reason_detail="Memori baru disimpan secara lokal.",
        )

    def save_candidate(
        self,
        candidate: MemoryCandidate,
        *,
        allow_user_manual_edit: bool = False,
        explicit_owner_authorization: bool = False,
        now_utc: Optional[datetime] = None,
    ) -> MemorySaveOutcome:
        """Validate and persist a candidate memory with dedup & conflict handling.

        - Exact normalized duplicate (same category + key + value) -> ``duplicate``
        - Same active ``(category, memory_key)`` with different value ->
          prefers explicit newer statement, updates/supersedes cleanly, and
          writes a local ``memory_history`` audit record.
        - Temporary context without explicit ``expires_at`` automatically gets
          ``now + temp_memory_expiry_days``.
        """
        if not self.persistence_allowed():
            return MemorySaveOutcome(
                action="rejected_policy",
                reason_code=REASON_MEMORY_DISABLED,
                reason_detail="Memori tidak disimpan untuk profil ini.",
            )
        decision = self._evaluate_candidate(
            candidate,
            allow_user_manual_edit=allow_user_manual_edit,
            explicit_owner_authorization=explicit_owner_authorization,
        )
        if not decision.allowed:
            action = (
                "rejected_low_confidence"
                if decision.reason_code == "low_confidence"
                else "rejected_policy"
            )
            return MemorySaveOutcome(
                action=action,
                reason_code=decision.reason_code,
                reason_detail=decision.reason_detail,
            )

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="microseconds")
        default_temp_days = self.get_temp_expiry_days()

        with self._transaction() as conn:
            self._expire_stale_in_tx(conn, now_dt=now_dt, now_iso=now_iso)
            return self._save_validated_candidate_in_tx(
                conn,
                candidate,
                privacy_class=decision.privacy_class,
                allow_user_manual_edit=allow_user_manual_edit,
                explicit_owner_authorization=explicit_owner_authorization,
                now_dt=now_dt,
                now_iso=now_iso,
                default_temp_expiry_days=default_temp_days,
            )

    def verify_facts_readback(self, memory_ids: Sequence[str]) -> tuple[str, ...]:
        """Perform a fresh SQLite read-back query confirming active persisted memory_ids."""
        clean_ids = [str(mid).strip() for mid in memory_ids if str(mid or "").strip()]
        if not clean_ids:
            return ()
        placeholders = ",".join("?" for _ in clean_ids)
        with self._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT memory_id FROM memory_items
                WHERE profile_id = active_profile()
                  AND status = 'active'
                  AND memory_id IN ({placeholders})
                """,
                tuple(clean_ids),
            ).fetchall()
        found = {str(r["memory_id"]) for r in rows}
        return tuple(mid for mid in clean_ids if mid in found)

    def save_candidates_batch(
        self,
        candidates: Sequence[MemoryCandidate],
        *,
        allow_user_manual_edit: bool = False,
        explicit_owner_authorization: bool = False,
        now_utc: Optional[datetime] = None,
    ) -> MemoryBatchSaveResult:
        """Persist a batch of memory candidates in a single safe transaction.

        Every candidate is processed (never stops at the first item). Each valid item
        is isolated by a SQLite ``SAVEPOINT`` inside the outer transaction so a per-item
        failure rolls back ONLY that item while committing valid items cleanly and
        reporting an honest ``partial_success`` or ``failed`` status with exact reasons.
        """
        if not candidates:
            return MemoryBatchSaveResult(status="empty")

        if not self.persistence_allowed():
            rejected_items = tuple(
                MemoryBatchItemResult(
                    category=(c.category or "").strip().lower(),
                    memory_key=_norm(c.memory_key),
                    memory_value=_WS_RE.sub(" ", (c.memory_value or "").strip()),
                    detail=self._clean_detail(c.detail),
                    action="rejected_policy",
                    reason_code=REASON_MEMORY_DISABLED,
                    reason_detail="Memori tidak disimpan untuk profil ini.",
                )
                for c in candidates
            )
            return MemoryBatchSaveResult(
                status="failed",
                rejected_count=len(rejected_items),
                items=rejected_items,
            )

        # Deduplicate identical (category, memory_key) within the incoming batch while
        # preserving order and preferring higher-confidence / richer-detail entries.
        deduped: list[MemoryCandidate] = []
        sig_index: dict[tuple[str, str], int] = {}
        for cand in candidates:
            sig = ((cand.category or "").strip().lower(), _norm(cand.memory_key))
            if sig in sig_index:
                prev_idx = sig_index[sig]
                prev = deduped[prev_idx]
                merged_detail = self._clean_detail(cand.detail) or self._clean_detail(prev.detail)
                if cand.confidence > prev.confidence or (
                    cand.confidence == prev.confidence and len(cand.memory_value) > len(prev.memory_value)
                ):
                    deduped[prev_idx] = replace(cand, detail=merged_detail)
                elif merged_detail != prev.detail:
                    deduped[prev_idx] = replace(prev, detail=merged_detail)
            else:
                sig_index[sig] = len(deduped)
                deduped.append(cand)

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="microseconds")
        default_temp_days = self.get_temp_expiry_days()

        results: list[MemoryBatchItemResult] = []
        created_count = 0
        updated_count = 0
        duplicate_count = 0
        rejected_count = 0
        failed_count = 0

        with self._transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            self._expire_stale_in_tx(conn, now_dt=now_dt, now_iso=now_iso)

            for idx, cand in enumerate(deduped):
                cat = (cand.category or "").strip().lower()
                key = _norm(cand.memory_key)
                val = _WS_RE.sub(" ", (cand.memory_value or "").strip())
                det = self._clean_detail(cand.detail)

                decision = self._evaluate_candidate(
                    cand,
                    allow_user_manual_edit=allow_user_manual_edit,
                    explicit_owner_authorization=explicit_owner_authorization,
                )
                if not decision.allowed:
                    action = (
                        "rejected_low_confidence"
                        if decision.reason_code == "low_confidence"
                        else "rejected_policy"
                    )
                    rejected_count += 1
                    results.append(
                        MemoryBatchItemResult(
                            category=cat,
                            memory_key=key,
                            memory_value=val,
                            detail=det,
                            action=action,
                            reason_code=decision.reason_code,
                            reason_detail=decision.reason_detail,
                        )
                    )
                    continue

                sp = f"sp_mem_batch_{idx}"
                conn.execute(f"SAVEPOINT {sp}")
                try:
                    outcome = self._save_validated_candidate_in_tx(
                        conn,
                        cand,
                        privacy_class=decision.privacy_class,
                        allow_user_manual_edit=allow_user_manual_edit,
                        explicit_owner_authorization=explicit_owner_authorization,
                        now_dt=now_dt,
                        now_iso=now_iso,
                        default_temp_expiry_days=default_temp_days,
                    )
                    conn.execute(f"RELEASE SAVEPOINT {sp}")
                except Exception as exc:
                    try:
                        conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                        conn.execute(f"RELEASE SAVEPOINT {sp}")
                    except sqlite3.Error:
                        pass
                    failed_count += 1
                    logger.warning(
                        "Batch memory item failed safely (key=%s, err=%s): %s",
                        key,
                        type(exc).__name__,
                        exc,
                    )
                    results.append(
                        MemoryBatchItemResult(
                            category=cat,
                            memory_key=key,
                            memory_value=val,
                            detail=det,
                            action="failed",
                            reason_code=type(exc).__name__,
                            reason_detail=str(exc) or "Gagal menulis ke database SQLite.",
                        )
                    )
                    continue

                if outcome.action == "created":
                    created_count += 1
                elif outcome.action == "updated":
                    updated_count += 1
                elif outcome.action == "duplicate":
                    duplicate_count += 1
                elif outcome.action in ("rejected_policy", "rejected_low_confidence"):
                    rejected_count += 1
                else:
                    failed_count += 1

                results.append(
                    MemoryBatchItemResult(
                        category=outcome.memory.category if outcome.memory else cat,
                        memory_key=outcome.memory.memory_key if outcome.memory else key,
                        memory_value=outcome.memory.memory_value if outcome.memory else val,
                        detail=outcome.memory.detail if outcome.memory else det,
                        action=outcome.action,
                        memory=outcome.memory,
                        superseded_memory_id=outcome.superseded_memory_id,
                        reason_code=outcome.reason_code,
                        reason_detail=outcome.reason_detail,
                    )
                )

        bad_total = failed_count + rejected_count
        good_total = created_count + updated_count + duplicate_count
        if bad_total == 0:
            if (created_count + updated_count) > 0:
                status = "success"
            elif duplicate_count > 0:
                status = "duplicate_only"
            else:
                status = "empty"
        elif good_total > 0:
            status = "partial_success"
        else:
            status = "failed"

        return MemoryBatchSaveResult(
            status=status,
            created_count=created_count,
            updated_count=updated_count,
            duplicate_count=duplicate_count,
            rejected_count=rejected_count,
            failed_count=failed_count,
            items=tuple(results),
        )

    def _expire_stale_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        now_dt: datetime,
        now_iso: str,
    ) -> int:
        rows = conn.execute(
            """
            SELECT memory_id, category, memory_key, memory_value, expires_at
            FROM memory_items
            WHERE profile_id = active_profile() AND status = 'active' AND expires_at IS NOT NULL
            """
        ).fetchall()
        expired_count = 0
        for row in rows:
            exp_dt = parse_iso_utc(row["expires_at"])
            if exp_dt is not None and exp_dt <= now_dt:
                mid = str(row["memory_id"])
                conn.execute(
                    """
                    UPDATE memory_items
                    SET status = 'expired', updated_at = ?
                    WHERE profile_id = active_profile() AND memory_id = ?
                    """,
                    (now_iso, mid),
                )
                self._fts_upsert(
                    conn,
                    mid,
                    str(row["category"]),
                    str(row["memory_key"]),
                    str(row["memory_value"]),
                    MemoryStatus.EXPIRED.value,
                )
                self._insert_history(
                    conn,
                    memory_id=mid,
                    action="expired",
                    old_value=str(row["memory_value"]),
                    new_value=str(row["memory_value"]),
                    old_status=MemoryStatus.ACTIVE.value,
                    new_status=MemoryStatus.EXPIRED.value,
                    source_request_id=None,
                    reason="Masa berlaku memori sementara telah habis.",
                    timestamp=now_iso,
                )
                expired_count += 1
        return expired_count

    def expire_stale_memories(self, now_utc: Optional[datetime] = None) -> int:
        """Mark active memories whose ``expires_at`` has passed as ``expired``."""
        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="microseconds")
        with self._transaction() as conn:
            return self._expire_stale_in_tx(conn, now_dt=now_dt, now_iso=now_iso)

    def get_memory(self, memory_id: str) -> Optional[MemoryItem]:
        with self._transaction() as conn:
            row = conn.execute(
                _SELECT_OWN_MEMORY,
                (memory_id,),
            ).fetchone()
            return self._row_to_item(row) if row is not None else None

    def list_memories(
        self,
        *,
        category: Optional[str] = None,
        status: Optional[str] = MemoryStatus.ACTIVE.value,
        search_query: Optional[str] = None,
        include_expired_sweep: bool = True,
        now_utc: Optional[datetime] = None,
        limit: int = 200,
    ) -> list[MemoryItem]:
        """List stored memories with optional category, status, and keyword filters."""
        if include_expired_sweep:
            self.expire_stale_memories(now_utc=now_utc)

        clauses: list[str] = ["profile_id = active_profile()"]
        params: list[Any] = []
        if status and status != "all":
            if status not in VALID_MEMORY_STATUSES:
                raise MemoryStoreError(f"Unsupported status filter: {status!r}")
            clauses.append("status = ?")
            params.append(status)
        else:
            # Never show hard-deleted memories in normal UI lists
            clauses.append("status != 'deleted'")

        if category and category != "all":
            if category not in VALID_MEMORY_CATEGORIES:
                raise MemoryStoreError(f"Unsupported category filter: {category!r}")
            clauses.append("category = ?")
            params.append(category)

        if search_query and search_query.strip():
            like_pat = f"%{search_query.strip().lower()}%"
            clauses.append(
                "(LOWER(memory_key) LIKE ? OR LOWER(memory_value) LIKE ? OR LOWER(category) LIKE ? OR LOWER(COALESCE(detail, '')) LIKE ?)"
            )
            params.extend([like_pat, like_pat, like_pat, like_pat])

        params.append(max(1, int(limit)))

        with self._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM memory_items
                WHERE {' AND '.join(clauses)}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._row_to_item(r) for r in rows]

    def update_memory(
        self,
        memory_id: str,
        *,
        memory_value: Optional[str] = None,
        category: Optional[str] = None,
        importance: Optional[float] = None,
        expires_at: Optional[str] = None,
        clear_expiration: bool = False,
        detail: Optional[str] = None,
        reason: str = "Diubah oleh pengguna.",
    ) -> MemoryItem:
        """Edit an existing personal memory with policy validation and audit trail."""
        existing = self.get_memory(memory_id)
        if existing is None or existing.status == MemoryStatus.DELETED.value:
            raise MemoryStoreError(f"Memori tidak ditemukan: {memory_id}")

        new_cat = (category or existing.category).strip().lower()
        new_val = _WS_RE.sub(" ", (memory_value if memory_value is not None else existing.memory_value).strip())
        new_detail = self._clean_detail(detail) if detail is not None else existing.detail
        new_imp = (
            round(max(0.0, min(1.0, float(importance))), 4)
            if importance is not None
            else existing.importance
        )
        new_exp = None if clear_expiration else (expires_at if expires_at is not None else existing.expires_at)

        decision = self._policy.evaluate(
            category=new_cat,
            memory_key=existing.memory_key,
            memory_value=new_val,
            confidence=1.0,
            allow_user_manual_edit=True,
        )
        if not decision.allowed:
            raise MemoryPolicyRejectedError(decision.reason_code, decision.reason_detail)
        if new_detail:
            det_violation = self._policy.contains_sensitive_or_prohibited_content(new_detail)
            if det_violation is not None:
                raise MemoryPolicyRejectedError(det_violation[0], det_violation[1])

        now_iso = utc_now_iso()
        new_hash = compute_memory_content_hash(new_cat, existing.memory_key, new_val)

        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE memory_items
                SET category = ?,
                    memory_value = ?,
                    detail = ?,
                    importance = ?,
                    expires_at = ?,
                    updated_at = ?,
                    privacy_class = ?,
                    content_hash = ?
                WHERE profile_id = active_profile() AND memory_id = ?
                """,
                (
                    new_cat,
                    new_val,
                    new_detail,
                    new_imp,
                    new_exp,
                    now_iso,
                    PrivacyClass.USER_EDITED_LOCAL.value,
                    new_hash,
                    memory_id,
                ),
            )
            self._fts_upsert(
                conn,
                memory_id,
                new_cat,
                existing.memory_key,
                new_val,
                existing.status,
                detail=new_detail,
            )
            self._insert_history(
                conn,
                memory_id=memory_id,
                action="user_edited",
                old_value=existing.memory_value,
                new_value=new_val,
                old_status=existing.status,
                new_status=existing.status,
                source_request_id=None,
                reason=reason,
                timestamp=now_iso,
            )
            if existing.status == MemoryStatus.ACTIVE.value:
                self._sync_profile_name(conn, existing.memory_key, new_val)
            refreshed = conn.execute(
                _SELECT_OWN_MEMORY,
                (memory_id,),
            ).fetchone()
            return self._row_to_item(refreshed)

    def archive_memory(self, memory_id: str) -> bool:
        """Archive a memory so it is excluded from active retrieval but kept for review."""
        existing = self.get_memory(memory_id)
        if existing is None or existing.status == MemoryStatus.DELETED.value:
            return False
        now_iso = utc_now_iso()
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE memory_items
                SET status = 'archived', updated_at = ?
                WHERE profile_id = active_profile() AND memory_id = ?
                """,
                (now_iso, memory_id),
            )
            self._fts_upsert(
                conn,
                memory_id,
                existing.category,
                existing.memory_key,
                existing.memory_value,
                MemoryStatus.ARCHIVED.value,
            )
            self._insert_history(
                conn,
                memory_id=memory_id,
                action="archived",
                old_value=existing.memory_value,
                new_value=existing.memory_value,
                old_status=existing.status,
                new_status=MemoryStatus.ARCHIVED.value,
                source_request_id=None,
                reason="Diarsipkan oleh pengguna.",
                timestamp=now_iso,
            )
        return True

    def restore_memory(self, memory_id: str) -> bool:
        """Restore an archived memory back to active status."""
        existing = self.get_memory(memory_id)
        if existing is None or existing.status != MemoryStatus.ARCHIVED.value:
            return False
        now_iso = utc_now_iso()
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE memory_items
                SET status = 'active', updated_at = ?
                WHERE profile_id = active_profile() AND memory_id = ?
                """,
                (now_iso, memory_id),
            )
            self._fts_upsert(
                conn,
                memory_id,
                existing.category,
                existing.memory_key,
                existing.memory_value,
                MemoryStatus.ACTIVE.value,
                detail=existing.detail,
            )
            self._insert_history(
                conn,
                memory_id=memory_id,
                action="restored",
                old_value=existing.memory_value,
                new_value=existing.memory_value,
                old_status=existing.status,
                new_status=MemoryStatus.ACTIVE.value,
                source_request_id=None,
                reason="Diaktifkan kembali oleh pengguna.",
                timestamp=now_iso,
            )
        return True

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory permanently so it can NEVER be retrieved again."""
        existing = self.get_memory(memory_id)
        if existing is None:
            return False
        now_iso = utc_now_iso()
        with self._transaction() as conn:
            self._fts_upsert(
                conn,
                memory_id,
                existing.category,
                existing.memory_key,
                existing.memory_value,
                MemoryStatus.DELETED.value,
            )
            conn.execute(
                "DELETE FROM memory_items WHERE profile_id = active_profile() AND memory_id = ?",
                (memory_id,),
            )
            self._insert_history(
                conn,
                memory_id=memory_id,
                action="deleted",
                old_value=None,  # Scrub deleted personal value from history too
                new_value=None,
                old_status=existing.status,
                new_status=MemoryStatus.DELETED.value,
                source_request_id=None,
                reason="Dihapus permanen oleh pengguna.",
                timestamp=now_iso,
            )
        return True

    def clear_all_memories(self) -> int:
        """Permanently clear the active profile's personal memories and index entries."""
        with self._transaction() as conn:
            count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memory_items WHERE profile_id = active_profile()"
                ).fetchone()[0]
            )
            if self._fts5_available:
                conn.execute(
                    """
                    DELETE FROM memory_items_fts WHERE memory_id IN (
                        SELECT memory_id FROM memory_items WHERE profile_id = active_profile())
                    """
                )
                conn.execute(
                    """
                    DELETE FROM memory_longitudinal_fts WHERE entity_id IN (
                        SELECT person_id FROM memory_people WHERE profile_id = active_profile()
                        UNION ALL
                        SELECT episode_id FROM memory_episodes WHERE profile_id = active_profile()
                        UNION ALL
                        SELECT thread_id FROM memory_threads WHERE profile_id = active_profile())
                    """
                )
            for table in (
                "memory_items",
                "memory_history",
                "memory_access_logs",
                "conversation_summaries",
                "memory_episode_people",
                "memory_episodes",
                "memory_threads",
                "memory_people",
                "memory_sensitive_records",
                "relationship_records",
            ):
                conn.execute(f"DELETE FROM {table} WHERE profile_id = active_profile()")
        logger.info("Cleared %d personal memory items at user request.", count)
        return count

    def retract_turn(self, request_id: str, *, since: str) -> int:
        """Undo what one message stored in the active space, after a speaker correction.

        Records created by the message are archived, and values it replaced are restored
        from ``memory_history``; nothing is deleted. A story it only extended is listed
        for the owner's review, because merged text cannot be split reliably.
        """
        now = utc_now_iso()
        reason = "Ditarik karena pesan ini diketik oleh orang lain."
        undone = 0
        with self._transaction() as conn:
            changes = conn.execute(
                """
                SELECT * FROM memory_history
                WHERE profile_id = active_profile() AND source_request_id = ?
                  AND action IN ('created', 'conflict_updated')
                ORDER BY timestamp DESC
                """,
                (request_id,),
            ).fetchall()
            for change in changes:
                row = conn.execute(_SELECT_OWN_MEMORY, (change["memory_id"],)).fetchone()
                if row is None or row["status"] != MemoryStatus.ACTIVE.value:
                    continue
                if row["memory_value"] != change["new_value"]:
                    continue  # already undone, or replaced since by a later message
                restored = change["old_value"] if change["action"] == "conflict_updated" else None
                status = MemoryStatus.ACTIVE.value if restored else MemoryStatus.ARCHIVED.value
                value = restored or row["memory_value"]
                conn.execute(
                    """
                    UPDATE memory_items
                    SET memory_value = ?, status = ?, updated_at = ?, content_hash = ?,
                        attribution_json = CASE WHEN ? THEN NULL ELSE attribution_json END
                    WHERE profile_id = active_profile() AND memory_id = ?
                    """,
                    (
                        value, status, now,
                        compute_memory_content_hash(row["category"], row["memory_key"], value),
                        restored is not None, row["memory_id"],
                    ),
                )
                self._fts_upsert(
                    conn,
                    row["memory_id"],
                    row["category"],
                    row["memory_key"],
                    value,
                    status,
                    detail=row["detail"] if "detail" in row.keys() else None,
                )
                self._insert_history(
                    conn, memory_id=row["memory_id"], action="speaker_corrected",
                    old_value=row["memory_value"], new_value=value, old_status=row["status"],
                    new_status=status, source_request_id=request_id, reason=reason, timestamp=now,
                )
                undone += 1
            for table, pk in (
                ("memory_people", "person_id"),
                ("memory_episodes", "episode_id"),
                ("memory_threads", "thread_id"),
            ):
                created = "source_request_id = ? AND created_at >= ?"
                if self._fts5_available:
                    conn.execute(
                        f"DELETE FROM memory_longitudinal_fts WHERE entity_id IN "
                        f"(SELECT {pk} FROM {table} WHERE profile_id = active_profile() AND {created})",
                        (request_id, since),
                    )
                # Without its key, the same story can be saved again if it was theirs after all
                reset = ", idempotency_key = NULL" if table == "memory_episodes" else ""
                undone += conn.execute(
                    f"UPDATE {table} SET status = 'archived', updated_at = ?{reset} "
                    f"WHERE profile_id = active_profile() AND {created}",
                    (now, request_id, since),
                ).rowcount
            undone += conn.execute(
                "UPDATE interaction_rules SET enabled = 0, updated_at = ? "
                "WHERE profile_id = active_profile() AND source_request_id = ? AND created_at >= ?",
                (now, request_id, since),
            ).rowcount
            undone += conn.execute(
                "UPDATE memory_sensitive_records SET status = 'deleted', updated_at = ? "
                "WHERE profile_id = active_profile() AND source_request_id = ? AND created_at >= ?",
                (now, request_id, since),
            ).rowcount
            extended = conn.execute(
                """
                SELECT DISTINCT r.episode_id FROM memory_episode_revisions r
                JOIN memory_episodes e ON e.episode_id = r.episode_id
                WHERE r.profile_id = active_profile() AND r.source_request_id = ?
                  AND e.status != 'archived'
                """,
                (request_id,),
            ).fetchall()
            for row in extended:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO profile_ownership_review (
                        review_id, table_name, record_id, reason_code, detail,
                        provisional_profile_id, status, created_at
                    ) VALUES (?, 'memory_episodes', ?, 'speaker_corrected', ?, active_profile(),
                              'pending', ?)
                    """,
                    (str(uuid.uuid4()), row["episode_id"], reason, now),
                )
        undone += self.longitudinal.take_back_about_people(request_id)
        logger.info("Retracted %d records of a message typed by someone else.", undone)
        return undone

    def get_memory_history(self, memory_id: str, limit: int = 30) -> list[MemoryHistoryEntry]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memory_history
                WHERE profile_id = active_profile() AND memory_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (memory_id, max(1, int(limit))),
            ).fetchall()
            return [
                MemoryHistoryEntry(
                    history_id=str(r["history_id"]),
                    memory_id=str(r["memory_id"]),
                    action=str(r["action"]),
                    old_value=r["old_value"],
                    new_value=r["new_value"],
                    old_status=r["old_status"],
                    new_status=r["new_status"],
                    source_request_id=r["source_request_id"],
                    reason=str(r["reason"]),
                    timestamp=str(r["timestamp"]),
                )
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Access logging, extraction audit logging, summaries, local export
    # ------------------------------------------------------------------

    def record_memory_access(
        self,
        memory_ids: Sequence[str],
        *,
        request_id: Optional[str] = None,
        access_type: str = "retrieval",
        scores: Optional[dict[str, float]] = None,
    ) -> None:
        if not memory_ids:
            return
        now_iso = utc_now_iso()
        score_map = scores or {}
        with self._transaction() as conn:
            for mid in memory_ids:
                conn.execute(
                    """
                    UPDATE memory_items
                    SET last_accessed_at = ?
                    WHERE profile_id = active_profile() AND memory_id = ?
                    """,
                    (now_iso, mid),
                )
                conn.execute(
                    """
                    INSERT INTO memory_access_logs (
                        profile_id, access_id, memory_id, request_id, access_type, relevance_score, timestamp
                    )
                    VALUES (active_profile(), ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        mid,
                        request_id,
                        access_type,
                        score_map.get(mid),
                        now_iso,
                    ),
                )

    def log_extraction_event(
        self,
        *,
        source_request_id: Optional[str],
        extraction_method: str,
        status: str,
        candidates_found: int = 0,
        saved_count: int = 0,
        updated_count: int = 0,
        duplicate_count: int = 0,
        rejected_policy_count: int = 0,
        rejected_low_confidence_count: int = 0,
        latency_ms: float = 0.0,
        error_type: Optional[str] = None,
    ) -> str:
        """Record metadata-only extraction audit (never logs raw text or rejected secrets)."""
        event_id = str(uuid.uuid4())
        if not self.active_profile.has_memory_space:
            return event_id
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_extraction_events (
                    profile_id, event_id, source_request_id, timestamp, extraction_method,
                    status, candidates_found, saved_count, updated_count,
                    duplicate_count, rejected_policy_count,
                    rejected_low_confidence_count, latency_ms, error_type
                )
                VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    source_request_id,
                    utc_now_iso(),
                    extraction_method,
                    status,
                    int(candidates_found),
                    int(saved_count),
                    int(updated_count),
                    int(duplicate_count),
                    int(rejected_policy_count),
                    int(rejected_low_confidence_count),
                    round(float(latency_ms), 2),
                    error_type,
                ),
            )
        return event_id

    def list_extraction_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memory_extraction_events
                WHERE profile_id = active_profile()
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_write_event(
        self,
        *,
        state: str,
        intent_type: str = "automatic_extraction",
        target_type: str = "episode",
        event_id: Optional[str] = None,
        source_request_id: Optional[str] = None,
        target_id: Optional[str] = None,
        topic: Optional[str] = None,
        state_history: Optional[Sequence[str]] = None,
        reason_code: Optional[str] = None,
        reason_detail: Optional[str] = None,
    ) -> str:
        """Persist or transition a verifiable memory write-state audit event (metadata only)."""
        norm_state = (state or "").strip().lower()
        if norm_state not in VALID_WRITE_EVENT_STATES:
            raise ValueError(f"Unsupported write event state: {state!r}")

        eid = event_id or str(uuid.uuid4())
        if not self.active_profile.has_memory_space:
            return eid
        now_iso = utc_now_iso()
        clean_detail = _WS_RE.sub(" ", (reason_detail or "").strip())[:220] or None
        clean_topic = _WS_RE.sub(" ", (topic or "").strip())[:60] or None

        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT state_history_json FROM memory_write_events "
                "WHERE profile_id = active_profile() AND event_id = ?",
                (eid,),
            ).fetchone()
            if existing is not None:
                try:
                    hist = list(json.loads(str(existing["state_history_json"] or "[]")))
                except Exception:
                    hist = []
                if state_history:
                    for st in state_history:
                        if not hist or hist[-1] != st:
                            hist.append(st)
                if not hist or hist[-1] != norm_state:
                    hist.append(norm_state)
                conn.execute(
                    """
                    UPDATE memory_write_events
                    SET target_id = COALESCE(?, target_id),
                        topic = COALESCE(?, topic),
                        state = ?,
                        state_history_json = ?,
                        reason_code = COALESCE(?, reason_code),
                        reason_detail = COALESCE(?, reason_detail),
                        updated_at = ?
                    WHERE profile_id = active_profile() AND event_id = ?
                    """,
                    (
                        target_id,
                        clean_topic,
                        norm_state,
                        json.dumps(hist, ensure_ascii=False),
                        reason_code,
                        clean_detail,
                        now_iso,
                        eid,
                    ),
                )
            else:
                hist = list(state_history) if state_history else [norm_state]
                if not hist:
                    hist = [norm_state]
                conn.execute(
                    """
                    INSERT INTO memory_write_events (
                        profile_id, event_id, source_request_id, intent_type, target_type,
                        target_id, topic, state, state_history_json,
                        reason_code, reason_detail, created_at, updated_at
                    ) VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        source_request_id,
                        (intent_type or "automatic_extraction")[:48],
                        (target_type or "episode")[:32],
                        target_id,
                        clean_topic,
                        norm_state,
                        json.dumps(hist, ensure_ascii=False),
                        reason_code,
                        clean_detail,
                        now_iso,
                        now_iso,
                    ),
                )
        return eid

    def list_write_events(
        self,
        *,
        limit: int = 40,
        state: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """List recent memory write-state audit events for monitoring & diagnostics."""
        with self._transaction() as conn:
            if state:
                rows = conn.execute(
                    """
                    SELECT * FROM memory_write_events
                    WHERE profile_id = active_profile() AND state = ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (state.strip().lower(), max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM memory_write_events
                    WHERE profile_id = active_profile()
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["state_history"] = list(json.loads(str(d.get("state_history_json") or "[]")))
                except Exception:
                    d["state_history"] = [d.get("state", "")]
                out.append(d)
            return out

    def save_conversation_summary(
        self,
        *,
        session_id: str,
        summary_text: str,
        topics: Sequence[str] = (),
        turn_count: int = 0,
    ) -> ConversationSummary:
        self.require_persistence()
        cleaned = _WS_RE.sub(" ", (summary_text or "").strip())
        violation = self._policy.contains_sensitive_or_prohibited_content(cleaned)
        if violation is not None:
            raise MemoryPolicyRejectedError(violation[0], violation[1])

        summary_id = str(uuid.uuid4())
        now_iso = utc_now_iso()
        clean_topics = tuple(t.strip() for t in topics if t and t.strip())
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO conversation_summaries (
                    profile_id, summary_id, session_id, summary_text, topics_json,
                    turn_count, created_at, updated_at
                )
                VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary_id,
                    session_id,
                    cleaned,
                    json.dumps(list(clean_topics), ensure_ascii=False),
                    max(0, int(turn_count)),
                    now_iso,
                    now_iso,
                ),
            )
        return ConversationSummary(
            summary_id=summary_id,
            session_id=session_id,
            summary_text=cleaned,
            topics=clean_topics,
            turn_count=max(0, int(turn_count)),
            created_at=now_iso,
            updated_at=now_iso,
        )

    def list_conversation_summaries(self, limit: int = 10) -> list[ConversationSummary]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversation_summaries
                WHERE profile_id = active_profile()
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            result: list[ConversationSummary] = []
            for r in rows:
                try:
                    raw_topics = json.loads(str(r["topics_json"]))
                    topics = tuple(str(x) for x in raw_topics) if isinstance(raw_topics, list) else ()
                except json.JSONDecodeError:
                    topics = ()
                result.append(
                    ConversationSummary(
                        summary_id=str(r["summary_id"]),
                        session_id=str(r["session_id"]),
                        summary_text=str(r["summary_text"]),
                        topics=topics,
                        turn_count=int(r["turn_count"]),
                        created_at=str(r["created_at"]),
                        updated_at=str(r["updated_at"]),
                    )
                )
            return result

    def export_memories_local(
        self,
        output_path: Path | str,
        *,
        include_archived: bool = True,
    ) -> Path:
        """Export user's local personal memories to a local JSON file (zero network)."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        items = self.list_memories(
            status="all" if include_archived else MemoryStatus.ACTIVE.value,
            limit=1000,
        )
        longitudinal_payload: dict[str, Any] = {}
        try:
            store = self.longitudinal
            status_filter = "all" if include_archived else "active"
            people = store.list_people(status=status_filter, limit=500)
            episodes = store.list_episodes(status=status_filter, limit=500)
            threads = store.list_threads(
                status="all" if include_archived else "ongoing",
                limit=200,
            )
            sensitive_meta = store.list_sensitive_records(include_deleted=False)
            longitudinal_payload = {
                "people": [asdict(p) for p in people],
                "episodes": [asdict(ep) for ep in episodes],
                "threads": [asdict(th) for th in threads],
                # Plaintext sensitive records are NEVER written to JSON export.
                "sensitive_record_count": len(sensitive_meta),
                "sensitive_records_masked": [asdict(s) for s in sensitive_meta],
            }
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.debug("Longitudinal export section skipped: %s", exc)

        payload = {
            "exported_at": utc_now_iso(),
            "privacy_notice": (
                "Data memori pribadi lokal CASSANDRA. Jangan unggah ke layanan "
                "eksternal tanpa peninjauan pribadi. Informasi sensitif terenkripsi "
                "tidak diekspor dalam bentuk teks biasa."
            ),
            "settings": {
                "auto_memory_enabled": self.is_auto_memory_enabled(),
                "temp_memory_expiry_days": self.get_temp_expiry_days(),
                "adaptive_greeting_enabled": self.is_adaptive_greeting_enabled(),
                "greeting_cooldown_minutes": self.get_greeting_cooldown_minutes(),
            },
            "count": len(items),
            "memories": [asdict(item) for item in items],
            "longitudinal": longitudinal_payload,
        }
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target
