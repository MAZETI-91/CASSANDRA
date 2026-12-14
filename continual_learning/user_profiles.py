"""Memory spaces, the active speaker, and the ownership schema (M5.5, M5.6).

A profile is an internal ownership boundary: the place where one person's memories
live. It is not an account that anybody logs into.

- ``ActiveSpeaker``     who is talking, how sure CASSANDRA is, and what they may do.
- ``UserProfileStore``  persists the owner, everybody who introduced themself, and one
  reserved ``guest`` space for speakers without a name. Only people who agreed have
  memories; of everybody else there is a name and a log of visits (M5.6.2).
- ``ProfileContext``    tells every store which space a query belongs to.
- ``ensure_profile_schema`` adds ``profile_id`` ownership to all personal tables.

This module must not import ``experience_store`` or the ``memory`` package because
both of them depend on it.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from core.identity_signals import EVIDENCE_CONFIDENCE, IdentityEvidence, IdentityState

logger = logging.getLogger(__name__)

ASSISTANT_RESERVED_NAME = "cassandra"
GENERIC_OWNER_NAME = "Pemilik"
GUEST_PROFILE_ID = "user_guest"
GUEST_DISPLAY_NAME = "Tamu"

PRIVACY_ALLOW_SELF_DELETE = "allow_self_delete"
PRIVACY_EPHEMERAL = "ephemeral"

# Visits of people who did not agree to be remembered are kept this long
VISIT_RETENTION_DAYS = 90
MAX_HIGHLIGHTS = 8


class ConsentState(str, Enum):
    """Whether a person agreed that CASSANDRA remembers what they say."""

    NOT_ASKED = "not_asked"
    GIVEN = "given"
    DECLINED = "declined"


class LinkEvidence(str, Enum):
    """Why somebody who talked is taken for a person the owner told about."""

    SELF = "self"  # they said so when asked
    OWNER = "owner"


class ProfileType(str, Enum):
    OWNER = "owner"
    SECONDARY = "secondary"
    GUEST = "guest"


PROFILE_TYPE_LABELS_ID: dict[str, str] = {
    ProfileType.OWNER.value: "Pemilik",
    ProfileType.SECONDARY.value: "Diingat dengan izin",
    ProfileType.GUEST.value: "Isinya tidak disimpan",
}


class ProfileError(RuntimeError):
    """Base error for profile identity operations."""


class ProfileNotSelectedError(ProfileError):
    """Raised when personal data is requested before a profile was selected."""


class ProfileNotFoundError(ProfileError):
    """Raised when a profile does not exist or is deactivated."""


class ProfilePermissionError(ProfileError):
    """Raised when a profile attempts an action reserved for the owner."""


@dataclass(frozen=True)
class UserProfile:
    """One person's memory space (or the reserved space that stores nothing)."""

    profile_id: str
    display_name: str
    preferred_name: Optional[str]
    profile_type: str
    created_at: str
    updated_at: str
    last_active_at: Optional[str]
    memory_enabled: bool
    is_active: bool
    privacy_settings: dict[str, Any] = field(default_factory=dict)
    known_person_id: Optional[str] = None  # the same person in the owner's own memories
    consented_at: Optional[str] = None
    consent_state: str = ConsentState.GIVEN.value
    full_name: Optional[str] = None
    aliases: tuple[str, ...] = ()
    identity_evidence: Optional[str] = None  # how they were recognised when they introduced themself
    identity_confidence: Optional[float] = None
    link_evidence: Optional[str] = None
    distinct_from: tuple[str, ...] = ()  # people of the owner they said they are not

    @property
    def is_owner(self) -> bool:
        return self.profile_type == ProfileType.OWNER.value

    @property
    def is_guest(self) -> bool:
        return self.profile_type == ProfileType.GUEST.value

    @property
    def known_names(self) -> tuple[str, ...]:
        """Real names of this person. Empty for guests and an owner not yet named."""
        if self.is_guest:
            return ()
        names = [self.preferred_name, self.display_name, self.full_name, *self.aliases]
        return tuple(
            dict.fromkeys(n for n in names if n and n != GENERIC_OWNER_NAME)
        )

    @property
    def type_label(self) -> str:
        return PROFILE_TYPE_LABELS_ID.get(self.profile_type, self.profile_type)

    @property
    def has_memory_space(self) -> bool:
        """False for people who never agreed, of whom only visits are known."""
        return not self.is_guest and self.consent_state == ConsentState.GIVEN.value

    @property
    def persists_memory(self) -> bool:
        return self.memory_enabled and self.has_memory_space

    @property
    def may_delete_own_data(self) -> bool:
        if self.is_owner:
            return True
        return bool(self.privacy_settings.get(PRIVACY_ALLOW_SELF_DELETE, True))


class SpeakerRole(str, Enum):
    OWNER = "owner"
    PERSON = "person"  # somebody else, known by name
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class SpeakerPermissions:
    """What the active speaker may reach. Being recognised grants nothing by itself."""

    own_memory: bool  # recall from the speaker's own space
    sensitive_records: bool  # read vault data such as the home address out loud
    administer: bool  # manage people, models, and the database


# Typing a name is a claim. Only opening the app or pressing the owner's button is an
# action on the device itself.
_DEVICE_EVIDENCE = frozenset({IdentityEvidence.LAUNCH, IdentityEvidence.DEVICE_CONFIRMATION})


@dataclass(frozen=True)
class ActiveSpeaker:
    """Who is talking right now, separate from who owns the device."""

    profile_id: str
    role: SpeakerRole
    name: Optional[str]
    state: IdentityState
    evidence: IdentityEvidence
    confidence: float
    known_person_id: Optional[str] = None
    is_remembered: bool = False  # what they say may be stored and recalled

    @classmethod
    def of(
        cls, profile: UserProfile, evidence: IdentityEvidence = IdentityEvidence.LAUNCH
    ) -> "ActiveSpeaker":
        """Speaker who owns ``profile``; nobody in particular for the guest space."""
        if profile.is_guest:
            return cls.unknown(profile.profile_id)
        return cls(
            profile_id=profile.profile_id,
            role=SpeakerRole.OWNER if profile.is_owner else SpeakerRole.PERSON,
            name=profile.preferred_name or (None if profile.is_owner else profile.display_name),
            state=IdentityState.IDENTIFIED,
            evidence=evidence,
            confidence=EVIDENCE_CONFIDENCE[evidence],
            known_person_id=profile.known_person_id,
            is_remembered=profile.has_memory_space,
        )

    @classmethod
    def unknown(cls, guest_space: str = GUEST_PROFILE_ID) -> "ActiveSpeaker":
        return cls(
            guest_space, SpeakerRole.UNKNOWN, None,
            IdentityState.UNKNOWN, IdentityEvidence.NONE, 0.0,
        )

    @property
    def is_owner(self) -> bool:
        return self.role is SpeakerRole.OWNER

    @property
    def is_unknown(self) -> bool:
        return self.role is SpeakerRole.UNKNOWN

    @property
    def has_record(self) -> bool:
        """True for everybody CASSANDRA can tell apart from others later."""
        return self.profile_id != GUEST_PROFILE_ID

    @property
    def permissions(self) -> SpeakerPermissions:
        used_device = self.evidence in _DEVICE_EVIDENCE
        return SpeakerPermissions(
            own_memory=self.is_remembered,
            sensitive_records=self.is_remembered and used_device,
            administer=self.is_owner and used_device,
        )


@dataclass(frozen=True)
class ConversationSession:
    """Immutable identity lock: every message of a session belongs to one speaker."""

    session_id: str
    profile_id: str
    profile_type: str
    started_at: str
    speaker: Optional[ActiveSpeaker] = None

    @property
    def is_guest(self) -> bool:
        return self.profile_type == ProfileType.GUEST.value


@dataclass(frozen=True)
class Visit:
    """One conversation of somebody other than the owner, as the owner may see it.

    ``highlights`` are the person's own sentences and exist only for people who agreed to
    be remembered. ``topics`` are general labels.
    """

    session_id: str
    profile_id: str
    name: Optional[str]
    started_at: str
    ended_at: Optional[str]
    turn_count: int
    evidence: Optional[str]
    confidence: Optional[float]
    identity_state: Optional[str]
    topics: tuple[str, ...] = ()
    highlights: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ProfileMemoryStats:
    """Counts only. Safe to show to the owner without exposing private content."""

    memories: int = 0
    people: int = 0
    episodes: int = 0
    ongoing_threads: int = 0
    interaction_rules: int = 0
    sensitive_records: int = 0
    feedback_records: int = 0


@dataclass(frozen=True)
class OwnershipReview:
    """A migrated record whose owner could not be established with certainty."""

    review_id: str
    table_name: str
    record_id: str
    reason_code: str
    detail: str
    provisional_profile_id: Optional[str]
    status: str
    created_at: str

    @property
    def is_quarantined(self) -> bool:
        return self.provisional_profile_id is None


class ProfileContext:
    """Resolves the speaker, and the space that owns the current operation.

    ``activate`` sets both for the whole application. ``bound`` pins them for the calling
    thread only, so background work keeps writing to the space of whoever sent the
    message even when somebody else is already talking.
    """

    def __init__(self, profile_id: Optional[str] = None) -> None:
        self._active: tuple[Optional[str], Optional[ActiveSpeaker]] = (profile_id, None)
        self._local = threading.local()

    def _current(self) -> tuple[Optional[str], Optional[ActiveSpeaker]]:
        stack = getattr(self._local, "stack", None)
        return stack[-1] if stack else self._active

    @property
    def active_profile_id(self) -> Optional[str]:
        return self._current()[0]

    @property
    def speaker(self) -> Optional[ActiveSpeaker]:
        """The speaker, when the caller knows more than which space is in use."""
        return self._current()[1]

    def require(self) -> str:
        profile_id = self.active_profile_id
        if not profile_id:
            raise ProfileNotSelectedError(
                "Belum ada pembicara aktif, jadi data pribadi tidak dapat diakses."
            )
        return profile_id

    def activate(self, profile_id: str, speaker: Optional[ActiveSpeaker] = None) -> None:
        self._active = (profile_id, speaker)

    def clear(self) -> None:
        self._active = (None, None)

    @contextmanager
    def bound(self, profile_id: str, speaker: Optional[ActiveSpeaker] = None) -> Iterator[None]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        stack.append((profile_id, speaker))
        try:
            yield
        finally:
            stack.pop()


@contextmanager
def profile_transaction(
    db_path: Path | str, context: Optional[ProfileContext]
) -> Iterator[sqlite3.Connection]:
    """Open an atomic transaction on the local database.

    With a ``context`` the connection gets the SQL function ``active_profile()``.
    Every statement on a personal table must filter by it or insert it. Without a
    context the function does not exist, so such a statement fails instead of
    reading across profiles.
    """
    profile_id = context.require() if context is not None else None
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout = 10000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        if profile_id is not None:
            conn.create_function("active_profile", 0, lambda: profile_id, deterministic=True)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ----------------------------------------------------------------------
# Ownership schema
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class _OwnedTable:
    name: str
    pk: str
    holds_content: bool = True
    text_columns: tuple[str, ...] = ()
    parent: Optional[tuple[str, str, str]] = None  # (fk column, parent table, parent pk)


OWNED_TABLES: tuple[_OwnedTable, ...] = (
    _OwnedTable("memory_items", "memory_id"),
    _OwnedTable("memory_people", "person_id"),
    _OwnedTable("memory_threads", "thread_id", text_columns=("last_known_context",)),
    _OwnedTable("memory_episodes", "episode_id", text_columns=("summary",)),
    _OwnedTable("interaction_rules", "rule_id"),
    _OwnedTable("memory_sensitive_records", "record_id"),
    _OwnedTable("conversation_summaries", "summary_id"),
    _OwnedTable("feedback_records", "feedback_id", text_columns=("user_message",)),
    _OwnedTable("dataset_exports", "export_id"),
    _OwnedTable("relationship_records", "record_id"),
    _OwnedTable(
        "memory_episode_people", "rowid", parent=("episode_id", "memory_episodes", "episode_id")
    ),
    _OwnedTable(
        "memory_episode_revisions",
        "revision_id",
        parent=("episode_id", "memory_episodes", "episode_id"),
    ),
    _OwnedTable(
        "memory_history",
        "history_id",
        holds_content=False,
        parent=("memory_id", "memory_items", "memory_id"),
    ),
    _OwnedTable(
        "memory_access_logs",
        "access_id",
        holds_content=False,
        parent=("memory_id", "memory_items", "memory_id"),
    ),
    _OwnedTable("memory_extraction_events", "event_id", holds_content=False),
    _OwnedTable("memory_write_events", "event_id", holds_content=False),
)

# Tables whose uniqueness rule must become per-profile, so they are rebuilt.
_REBUILT_TABLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "memory_settings": (
        """
        CREATE TABLE {name} (
            profile_id TEXT NOT NULL REFERENCES user_profiles(profile_id),
            setting_key TEXT NOT NULL,
            setting_value TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (profile_id, setting_key)
        )
        """,
        ("setting_key", "setting_value", "updated_at"),
    ),
    "user_preferences": (
        """
        CREATE TABLE {name} (
            preference_id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES user_profiles(profile_id),
            preference_category TEXT NOT NULL,
            preference_value TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            active_status INTEGER NOT NULL DEFAULT 1
                CHECK(active_status IN (0, 1)),
            UNIQUE (profile_id, preference_category)
        )
        """,
        (
            "preference_id",
            "preference_category",
            "preference_value",
            "created_at",
            "updated_at",
            "active_status",
        ),
    ),
}

ALL_OWNED_TABLE_NAMES: tuple[str, ...] = tuple(t.name for t in OWNED_TABLES) + tuple(
    _REBUILT_TABLES
)

_OWNED_INDEXES: dict[str, str] = {
    "memory_items": "profile_id, status, category, memory_key",
    "memory_people": "profile_id, status, last_mentioned_at",
    "memory_threads": "profile_id, status, last_discussed_at",
    "memory_episodes": "profile_id, status, updated_at",
    "interaction_rules": "profile_id, normalized_trigger, enabled",
    "memory_sensitive_records": "profile_id, record_type, status",
    "conversation_summaries": "profile_id, updated_at",
    "feedback_records": "profile_id, timestamp",
    "memory_history": "profile_id, memory_id",
    "memory_access_logs": "profile_id, memory_id",
    "memory_extraction_events": "profile_id, timestamp",
    "memory_write_events": "profile_id, updated_at",
    "dataset_exports": "profile_id, timestamp",
    "memory_episode_people": "profile_id, person_id",
    "memory_episode_revisions": "profile_id, episode_id",
    "relationship_records": "profile_id, valid_until",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
        ).fetchone()
        is not None
    )


def _columns(conn: sqlite3.Connection, name: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({name})").fetchall()}


def _json_texts(raw: Any) -> tuple[str, ...]:
    try:
        values = json.loads(raw or "[]")
    except ValueError:
        return ()
    return tuple(str(v) for v in values) if isinstance(values, list) else ()


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")[:32]


def _unique_profile_id(conn: sqlite3.Connection, name: str) -> str:
    base = f"user_{_slug(name) or uuid.uuid4().hex[:8]}"
    candidate, n = base, 2
    while (
        candidate == GUEST_PROFILE_ID
        or conn.execute(
            "SELECT 1 FROM user_profiles WHERE profile_id = ?", (candidate,)
        ).fetchone()
    ):
        candidate, n = f"{base}_{n}", n + 1
    return candidate


_HONORIFICS = frozenset(
    {"bang", "kak", "kakak", "mas", "mbak", "pak", "bapak", "bu", "ibu", "si", "dek", "adik", "om", "tante"}
)


def name_tokens(*names: Optional[str]) -> set[str]:
    """Comparable tokens of one or more names, ignoring honorifics."""
    tokens: set[str] = set()
    for name in names:
        tokens.update(re.findall(r"[^\W\d_]+", (name or "").lower()))
    return tokens - _HONORIFICS


def _read_stored_names(conn: sqlite3.Connection) -> dict[str, str]:
    """Active ``profile.*`` names recorded before profiles existed."""
    if not _table_exists(conn, "memory_items"):
        return {}
    rows = conn.execute(
        """
        SELECT memory_key, memory_value FROM memory_items
        WHERE status = 'active' AND memory_key IN
            ('profile.preferred_name', 'profile.nickname', 'profile.name', 'profile.full_name')
        ORDER BY updated_at ASC
        """
    ).fetchall()
    return {str(r[0]): str(r[1]).strip() for r in rows if str(r[1]).strip()}


def _create_profile_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_profiles (
            profile_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            preferred_name TEXT,
            profile_type TEXT NOT NULL
                CHECK(profile_type IN ('owner', 'secondary', 'guest')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_active_at TEXT,
            memory_enabled INTEGER NOT NULL DEFAULT 1 CHECK(memory_enabled IN (0, 1)),
            is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1)),
            privacy_settings TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    for singleton in (ProfileType.OWNER.value, ProfileType.GUEST.value):
        conn.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS idx_user_profiles_single_{singleton} "
            f"ON user_profiles (profile_type) WHERE profile_type = '{singleton}'"
        )
    # Metadata only: raw messages are never stored here.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_sessions (
            session_id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES user_profiles(profile_id),
            started_at TEXT NOT NULL,
            ended_at TEXT,
            end_reason TEXT,
            turn_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_conversation_sessions_profile "
        "ON conversation_sessions (profile_id, started_at)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS profile_ownership_review (
            review_id TEXT PRIMARY KEY,
            table_name TEXT NOT NULL,
            record_id TEXT NOT NULL,
            reason_code TEXT NOT NULL,
            detail TEXT NOT NULL DEFAULT '',
            provisional_profile_id TEXT REFERENCES user_profiles(profile_id),
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK(status IN ('pending', 'assigned', 'deleted')),
            resolved_profile_id TEXT,
            created_at TEXT NOT NULL,
            resolved_at TEXT,
            UNIQUE (table_name, record_id)
        )
        """
    )


def _ensure_system_profiles(conn: sqlite3.Connection) -> str:
    """Create the single owner (from verified stored names) and the guest identity."""
    now = _utc_now_iso()
    row = conn.execute(
        "SELECT profile_id FROM user_profiles WHERE profile_type = 'owner'"
    ).fetchone()
    if row is not None:
        owner_id = str(row[0])
    else:
        names = _read_stored_names(conn)
        legacy = names.get("profile.name", "")
        preferred = (
            names.get("profile.preferred_name")
            or names.get("profile.nickname")
            or (legacy if len(legacy.split()) == 1 else None)
        )
        display = preferred or names.get("profile.full_name") or legacy or GENERIC_OWNER_NAME
        owner_id = _unique_profile_id(conn, "owner" if display == GENERIC_OWNER_NAME else display)
        conn.execute(
            """
            INSERT INTO user_profiles (
                profile_id, display_name, preferred_name, profile_type,
                created_at, updated_at, memory_enabled, is_active, privacy_settings
            ) VALUES (?, ?, ?, 'owner', ?, ?, 1, 1, ?)
            """,
            (owner_id, display, preferred, now, now, json.dumps({PRIVACY_ALLOW_SELF_DELETE: True})),
        )
        logger.info("Registered the existing primary user as the owner profile.")
    conn.execute(
        """
        INSERT OR IGNORE INTO user_profiles (
            profile_id, display_name, preferred_name, profile_type,
            created_at, updated_at, memory_enabled, is_active, privacy_settings
        ) VALUES (?, ?, NULL, 'guest', ?, ?, 0, 1, ?)
        """,
        (GUEST_PROFILE_ID, GUEST_DISPLAY_NAME, now, now, json.dumps({PRIVACY_EPHEMERAL: True})),
    )
    return owner_id


def _known_people_names(conn: sqlite3.Connection) -> set[str]:
    if not _table_exists(conn, "memory_people"):
        return set()
    names: set[str] = set()
    for canonical, aliases in conn.execute(
        "SELECT canonical_name, aliases_json FROM memory_people"
    ).fetchall():
        names |= name_tokens(str(canonical))
        try:
            names |= name_tokens(*[str(a) for a in json.loads(aliases or "[]")])
        except (TypeError, ValueError):
            pass
    return names


_STORED_INTRO_RE = re.compile(
    r"\b(?:nama(?:ku|\s+(?:saya|aku))(?:\s+(?:adalah|itu))?|(?:aku|saya|gue|gw)(?:\s+(?:ini|adalah|itu))?)"
    r"\s+([^\W\d_]{2,24})",
    re.IGNORECASE,
)
_STORED_HANDOVER_RE = re.compile(
    r"\b(?:yang|yg)\s+(?:tadi\s+|barusan\s+)?(?:ngobrol|chat|ngechat|ngetik|bicara|ngomong|pakai|pake|cerita)\b"
    r"[^.!?\n]{0,40}?\b(?:tu|tuh|itu|adalah|si)\s+([^\W\d_]{2,24})",
    re.IGNORECASE,
)


def _classify_uncertain_owner(
    text: str, *, owner_names: set[str], people_names: set[str]
) -> Optional[tuple[str, bool]]:
    """Return ``(reason_code, quarantine)`` when stored text casts doubt on its author.

    Quarantine is reserved for text in which a *known other person* introduces
    themselves. A retrospective remark about who was typing stays with the owner but
    is still flagged, because it proves the app was shared while being single-user.
    """
    others = people_names - owner_names
    for match in _STORED_INTRO_RE.finditer(text or ""):
        if match.group(1).lower() in others:
            return "introduced_as_other_person", True
    for match in _STORED_HANDOVER_RE.finditer(text or ""):
        if match.group(1).lower() in others:
            return "shared_usage_mentioned", False
    return None


def _flag_uncertain_records(
    conn: sqlite3.Connection, table: _OwnedTable, *, owner_id: str
) -> list[str]:
    """Record uncertain rows for review. Returns the ids that must stay unassigned."""
    if not table.text_columns:
        return []
    people_names = _known_people_names(conn)
    if not people_names:
        return []
    owner_names = name_tokens(*_read_stored_names(conn).values())
    quarantined: list[str] = []
    cols = ", ".join(table.text_columns)
    for row in conn.execute(f"SELECT {table.pk}, {cols} FROM {table.name}").fetchall():
        verdict = _classify_uncertain_owner(
            " ".join(str(v or "") for v in tuple(row)[1:]),
            owner_names=owner_names,
            people_names=people_names,
        )
        if verdict is None:
            continue
        reason, quarantine = verdict
        conn.execute(
            """
            INSERT OR IGNORE INTO profile_ownership_review (
                review_id, table_name, record_id, reason_code, detail,
                provisional_profile_id, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                str(uuid.uuid4()),
                table.name,
                str(row[0]),
                reason,
                "Ditandai saat migrasi multi-pengguna.",
                None if quarantine else owner_id,
                _utc_now_iso(),
            ),
        )
        if quarantine:
            quarantined.append(str(row[0]))
    return quarantined


def _add_ownership_column(
    conn: sqlite3.Connection, table: _OwnedTable, *, owner_id: str
) -> None:
    conn.execute(
        f"ALTER TABLE {table.name} ADD COLUMN profile_id TEXT REFERENCES user_profiles(profile_id)"
    )
    quarantined = _flag_uncertain_records(conn, table, owner_id=owner_id)
    if quarantined:
        marks = ", ".join("?" for _ in quarantined)
        conn.execute(
            f"UPDATE {table.name} SET profile_id = ? WHERE {table.pk} NOT IN ({marks})",
            (owner_id, *quarantined),
        )
    else:
        conn.execute(f"UPDATE {table.name} SET profile_id = ?", (owner_id,))
    if table.parent is not None:
        fk, parent, parent_pk = table.parent
        conn.execute(
            f"""
            UPDATE {table.name}
            SET profile_id = (
                SELECT p.profile_id FROM {parent} p WHERE p.{parent_pk} = {table.name}.{fk}
            )
            WHERE EXISTS (SELECT 1 FROM {parent} p WHERE p.{parent_pk} = {table.name}.{fk})
            """
        )


def _rebuild_per_profile_table(conn: sqlite3.Connection, name: str, *, owner_id: str) -> None:
    ddl, cols = _REBUILT_TABLES[name]
    tmp = f"{name}_per_profile"
    col_sql = ", ".join(cols)
    conn.execute(ddl.format(name=tmp))
    conn.execute(
        f"INSERT INTO {tmp} (profile_id, {col_sql}) SELECT ?, {col_sql} FROM {name}", (owner_id,)
    )
    conn.execute(f"DROP TABLE {name}")
    conn.execute(f"ALTER TABLE {tmp} RENAME TO {name}")


def _create_ownership_guards(conn: sqlite3.Connection) -> None:
    """Indexes and triggers that keep ownership correct even for a faulty query."""
    content_tables = {t.name for t in OWNED_TABLES if t.holds_content} | set(_REBUILT_TABLES)
    tracks_consent = "consent_state" in _columns(conn, "user_profiles")
    for t in ALL_OWNED_TABLE_NAMES:
        if not _table_exists(conn, t):
            continue
        if t in _OWNED_INDEXES:
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{t}_profile ON {t} ({_OWNED_INDEXES[t]})")
        conn.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS trg_{t}_owner_required
            BEFORE INSERT ON {t} WHEN NEW.profile_id IS NULL
            BEGIN SELECT RAISE(ABORT, '{t}: profile_id is required'); END
            """
        )
        conn.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS trg_{t}_owner_immutable
            BEFORE UPDATE OF profile_id ON {t}
            WHEN OLD.profile_id IS NOT NULL AND NEW.profile_id IS NOT OLD.profile_id
            BEGIN SELECT RAISE(ABORT, '{t}: profile_id is immutable'); END
            """
        )
        if t in content_tables:
            conn.execute(
                f"""
                CREATE TRIGGER IF NOT EXISTS trg_{t}_no_guest
                BEFORE INSERT ON {t}
                WHEN EXISTS (
                    SELECT 1 FROM user_profiles
                    WHERE profile_id = NEW.profile_id AND profile_type = 'guest'
                )
                BEGIN SELECT RAISE(ABORT, '{t}: guest sessions are not persisted'); END
                """
            )
        if t in content_tables and tracks_consent:
            conn.execute(
                f"""
                CREATE TRIGGER IF NOT EXISTS trg_{t}_needs_consent
                BEFORE INSERT ON {t}
                WHEN EXISTS (
                    SELECT 1 FROM user_profiles
                    WHERE profile_id = NEW.profile_id
                      AND COALESCE(consent_state, 'given') != 'given'
                )
                BEGIN SELECT RAISE(ABORT, '{t}: this person did not agree to be remembered'); END
                """
            )
    if _table_exists(conn, "memory_episode_people"):
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_episode_people_same_profile
            BEFORE INSERT ON memory_episode_people
            WHEN NEW.profile_id IS NOT (
                    SELECT profile_id FROM memory_episodes WHERE episode_id = NEW.episode_id)
              OR NEW.profile_id IS NOT (
                    SELECT profile_id FROM memory_people WHERE person_id = NEW.person_id)
            BEGIN SELECT RAISE(ABORT, 'memory_episode_people: cross-profile link'); END
            """
        )
    if _table_exists(conn, "memory_episodes") and _table_exists(conn, "memory_threads"):
        for verb, when in (("INSERT", "INSERT"), ("UPDATE", "UPDATE OF linked_thread_id")):
            conn.execute(
                f"""
                CREATE TRIGGER IF NOT EXISTS trg_episode_thread_same_profile_{verb.lower()}
                BEFORE {when} ON memory_episodes
                WHEN NEW.linked_thread_id IS NOT NULL AND EXISTS (
                    SELECT 1 FROM memory_threads
                    WHERE thread_id = NEW.linked_thread_id
                      AND profile_id IS NOT NEW.profile_id)
                BEGIN SELECT RAISE(ABORT, 'memory_episodes: cross-profile thread'); END
                """
            )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS trg_conversation_sessions_identity_lock
        BEFORE UPDATE OF profile_id ON conversation_sessions
        WHEN NEW.profile_id IS NOT OLD.profile_id
        BEGIN SELECT RAISE(ABORT, 'conversation_sessions: profile_id is locked'); END
        """
    )


def ensure_profile_schema(conn: sqlite3.Connection) -> list[str]:
    """Add profile ownership to every personal table. Idempotent and atomic.

    Returns the tables migrated by this call. Runs on every store initialization
    because the memory and feedback tables can be created by different stores.
    """
    to_migrate = [
        t for t in OWNED_TABLES
        if _table_exists(conn, t.name) and "profile_id" not in _columns(conn, t.name)
    ]
    to_rebuild = [
        n for n in _REBUILT_TABLES
        if _table_exists(conn, n) and "profile_id" not in _columns(conn, n)
    ]
    if _table_exists(conn, "user_profiles") and not to_migrate and not to_rebuild:
        return []

    # DDL autocommits in sqlite3's legacy mode unless a transaction is already open.
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    _create_profile_tables(conn)
    owner_id = _ensure_system_profiles(conn)
    for table in to_migrate:
        _add_ownership_column(conn, table, owner_id=owner_id)
    for name in to_rebuild:
        _rebuild_per_profile_table(conn, name, owner_id=owner_id)
    _create_ownership_guards(conn)

    broken = conn.execute("PRAGMA foreign_key_check").fetchall()
    if broken:
        raise ProfileError(
            f"Migrasi profil dibatalkan: {len(broken)} relasi foreign key tidak valid."
        )
    migrated = [t.name for t in to_migrate] + to_rebuild
    logger.info("Profile ownership applied to %d personal tables.", len(migrated))
    return migrated


_ColumnsByTable = dict[str, tuple[tuple[str, str], ...]]

_PERSON_COLUMNS: _ColumnsByTable = {
    "user_profiles": (("known_person_id", "TEXT"), ("consented_at", "TEXT")),
    "conversation_sessions": (("identity_evidence", "TEXT"), ("identity_confidence", "REAL")),
    "memory_items": (("attribution_json", "TEXT"),),
    "memory_episodes": (("attribution_json", "TEXT"),),
}

_SOCIAL_COLUMNS: _ColumnsByTable = {
    "user_profiles": (
        ("consent_state", "TEXT"),  # NULL before M5.6.2: those people had agreed
        ("full_name", "TEXT"),
        ("aliases_json", "TEXT"),
        ("identity_evidence", "TEXT"),
        ("identity_confidence", "REAL"),
        ("link_evidence", "TEXT"),
        ("distinct_from_json", "TEXT"),
    ),
    "conversation_sessions": (
        ("speaker_name", "TEXT"),
        ("identity_state", "TEXT"),
        ("topics_json", "TEXT"),
        ("highlights_json", "TEXT"),
    ),
}


def add_person_columns(conn: sqlite3.Connection) -> None:
    """Schema v9: who said a memory, and how a speaker was recognised. Only adds columns.

    Older rows keep NULL, which means "not recorded" rather than a guess.
    """
    _add_columns(conn, _PERSON_COLUMNS)


def add_social_schema(conn: sqlite3.Connection) -> None:
    """Schema v10: visits, consent, and where a relationship is known from. Only adds.

    A relationship belongs to the owner's records, whoever claimed it. ``valid_until``
    closes a record; nothing is overwritten, so earlier states stay readable.
    """
    _add_columns(conn, _SOCIAL_COLUMNS)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS relationship_records (
            record_id TEXT PRIMARY KEY,
            profile_id TEXT NOT NULL REFERENCES user_profiles(profile_id),
            person_profile_id TEXT,
            known_person_id TEXT,
            relationship_type TEXT NOT NULL,
            verification_status TEXT NOT NULL CHECK(verification_status IN
                ('SELF_CLAIMED', 'OWNER_CONFIRMED', 'OWNER_CORRECTED', 'DISPUTED', 'OUTDATED')),
            source TEXT NOT NULL CHECK(source IN ('owner', 'person')),
            source_name TEXT,
            session_id TEXT,
            statement TEXT,
            note TEXT,
            valid_from TEXT NOT NULL,
            valid_until TEXT,
            verified_at TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    _create_ownership_guards(conn)


def upgrade_memory_items_experience_schema(conn: sqlite3.Connection) -> None:
    """Schema v11: non-destructively expand memory_items category CHECK to include 'experience'
    and add optional nullable 'detail' column while preserving 100% of existing rows, profile
    ownership, indexes, and triggers across all profiles.
    """
    if not _table_exists(conn, "memory_items"):
        return
    ddl_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='memory_items'"
    ).fetchone()
    ddl_sql = str(ddl_row[0]) if ddl_row and ddl_row[0] else ""
    existing_cols = _columns(conn, "memory_items")
    if "'experience'" in ddl_sql and "detail" in existing_cols:
        return

    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    before_count = int(conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0])
    conn.execute(
        """
        CREATE TABLE memory_items_v11 (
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
            profile_id TEXT REFERENCES user_profiles(profile_id),
            attribution_json TEXT,
            detail TEXT
        )
        """
    )
    base_cols = [
        "memory_id",
        "category",
        "memory_key",
        "memory_value",
        "source_request_id",
        "confidence",
        "importance",
        "created_at",
        "updated_at",
        "last_accessed_at",
        "expires_at",
        "status",
        "extraction_method",
        "privacy_class",
        "content_hash",
    ]
    for opt_col in ("profile_id", "attribution_json", "detail"):
        if opt_col in existing_cols:
            base_cols.append(opt_col)
    col_csv = ", ".join(base_cols)
    conn.execute(
        f"INSERT INTO memory_items_v11 ({col_csv}) SELECT {col_csv} FROM memory_items"
    )
    after_count = int(conn.execute("SELECT COUNT(*) FROM memory_items_v11").fetchone()[0])
    if after_count != before_count:
        raise ProfileError(
            f"Migrasi memory_items v11 gagal verifikasi jumlah baris ({before_count} != {after_count})."
        )
    conn.execute("DROP TABLE memory_items")
    conn.execute("ALTER TABLE memory_items_v11 RENAME TO memory_items")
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
    _create_ownership_guards(conn)
    broken = conn.execute("PRAGMA foreign_key_check").fetchall()
    if broken:
        raise ProfileError(
            f"Migrasi memory_items v11 dibatalkan: {len(broken)} relasi foreign key tidak valid."
        )


def _add_columns(conn: sqlite3.Connection, wanted: _ColumnsByTable) -> None:
    for table, columns in wanted.items():
        existing = _columns(conn, table)
        for name, sql_type in columns:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


def _delete_claims_of(conn: sqlite3.Connection, person_profile_id: str) -> None:
    """Remove what a person claimed. What the owner confirmed stays, as the owner's word."""
    conn.execute(
        "UPDATE relationship_records SET source = 'owner', source_name = NULL, statement = NULL, "
        "session_id = NULL, person_profile_id = NULL WHERE person_profile_id = ? "
        "AND verification_status IN ('OWNER_CONFIRMED', 'OWNER_CORRECTED') "
        "AND profile_id = (SELECT profile_id FROM user_profiles WHERE profile_type = 'owner')",
        (person_profile_id,),
    )
    conn.execute(
        "DELETE FROM relationship_records WHERE person_profile_id = ? AND source = 'person' "
        "AND profile_id = (SELECT profile_id FROM user_profiles WHERE profile_type = 'owner')",
        (person_profile_id,),
    )


# ----------------------------------------------------------------------
# Profile store
# ----------------------------------------------------------------------


class UserProfileStore:
    """Memory spaces, session identity records, and owner administration."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)

    def _transaction(self) -> Any:
        return profile_transaction(self._db_path, None)

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> UserProfile:
        try:
            privacy = json.loads(str(row["privacy_settings"] or "{}"))
        except ValueError:
            privacy = {}
        return UserProfile(
            profile_id=str(row["profile_id"]),
            display_name=str(row["display_name"]),
            preferred_name=row["preferred_name"],
            profile_type=str(row["profile_type"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_active_at=row["last_active_at"],
            memory_enabled=bool(row["memory_enabled"]),
            is_active=bool(row["is_active"]),
            privacy_settings=privacy if isinstance(privacy, dict) else {},
            known_person_id=row["known_person_id"],
            consented_at=row["consented_at"],
            consent_state=row["consent_state"] or ConsentState.GIVEN.value,
            full_name=row["full_name"],
            aliases=_json_texts(row["aliases_json"]),
            identity_evidence=row["identity_evidence"],
            identity_confidence=row["identity_confidence"],
            link_evidence=row["link_evidence"],
            distinct_from=_json_texts(row["distinct_from_json"]),
        )

    # -- lookup ---------------------------------------------------------

    def get(self, profile_id: str) -> UserProfile:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE profile_id = ?", (profile_id,)
            ).fetchone()
        if row is None:
            raise ProfileNotFoundError(f"Profil tidak ditemukan: {profile_id}")
        return self._row_to_profile(row)

    def get_owner(self) -> UserProfile:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE profile_type = 'owner'"
            ).fetchone()
        if row is None:
            raise ProfileNotFoundError("Profil pemilik belum terdaftar.")
        return self._row_to_profile(row)

    def get_guest(self) -> UserProfile:
        return self.get(GUEST_PROFILE_ID)

    def list_profiles(self, *, include_inactive: bool = False) -> list[UserProfile]:
        """People with a memory space, owner first. The guest space is not a person."""
        active_sql = "" if include_inactive else "AND is_active = 1"
        with self._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM user_profiles
                WHERE profile_type != 'guest' {active_sql}
                  AND COALESCE(consent_state, 'given') = 'given'
                ORDER BY CASE profile_type WHEN 'owner' THEN 0 ELSE 1 END, display_name
                """
            ).fetchall()
        return [self._row_to_profile(r) for r in rows]

    def list_visitors(self) -> list[UserProfile]:
        """People who introduced themself without agreeing to be remembered, latest first."""
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM user_profiles
                WHERE profile_type = 'secondary' AND COALESCE(consent_state, 'given') != 'given'
                ORDER BY last_active_at DESC
                """
            ).fetchall()
        return [self._row_to_profile(r) for r in rows]

    def stated_names(self) -> dict[str, list[str]]:
        """Names people gave for themself, such as a full name. Used to recognise them."""
        names: dict[str, list[str]] = {}
        with self._transaction() as conn:
            if not _table_exists(conn, "memory_items"):
                return names
            for profile_id, value in conn.execute(
                """
                SELECT profile_id, memory_value FROM memory_items
                WHERE status = 'active' AND memory_key IN
                    ('profile.full_name', 'profile.name', 'profile.nickname', 'profile.preferred_name')
                ORDER BY updated_at DESC
                """
            ):
                names.setdefault(profile_id, []).append(value)
        return names

    # -- registration & administration ----------------------------------

    @staticmethod
    def _clean_name(name: str) -> str:
        cleaned = re.sub(r"\s+", " ", (name or "").strip())
        if not 2 <= len(cleaned) <= 40 or not re.fullmatch(r"[^\W\d_][\w .'\-]*", cleaned):
            raise ProfileError("Nama harus 2-40 karakter dan diawali huruf.")
        if cleaned.lower() in (
            ASSISTANT_RESERVED_NAME, GUEST_DISPLAY_NAME.lower(), GENERIC_OWNER_NAME.lower()
        ):
            raise ProfileError(f'Nama "{cleaned}" dipakai oleh sistem. Pilih nama lain.')
        return cleaned

    def _require_unique_name(
        self, conn: sqlite3.Connection, name: str, *, exclude_id: str = ""
    ) -> None:
        row = conn.execute(
            """
            SELECT 1 FROM user_profiles
            WHERE profile_id != ? AND profile_type != 'guest'
              AND (LOWER(display_name) = LOWER(?) OR LOWER(COALESCE(preferred_name, '')) = LOWER(?))
            """,
            (exclude_id, name, name),
        ).fetchone()
        if row is not None:
            raise ProfileError(f'Orang bernama "{name}" sudah ada.')

    @staticmethod
    def _require_owner(actor: Optional[UserProfile]) -> None:
        if actor is None or not actor.is_owner:
            raise ProfilePermissionError("Hanya pemilik yang dapat melakukan tindakan ini.")

    def register_person(
        self, display_name: str, *, known_person_id: Optional[str] = None
    ) -> UserProfile:
        """Give a person their own memory space. Call only after that person agreed."""
        name = self._clean_name(display_name)
        now = _utc_now_iso()
        with self._transaction() as conn:
            self._require_unique_name(conn, name)
            profile_id = _unique_profile_id(conn, name)
            conn.execute(
                """
                INSERT INTO user_profiles (
                    profile_id, display_name, preferred_name, profile_type,
                    created_at, updated_at, memory_enabled, is_active, privacy_settings,
                    known_person_id, consented_at
                ) VALUES (?, ?, ?, 'secondary', ?, ?, 1, 1, ?, ?, ?)
                """,
                (
                    profile_id, name, name, now, now,
                    json.dumps({PRIVACY_ALLOW_SELF_DELETE: True}), known_person_id, now,
                ),
            )
        logger.info("A person agreed to be remembered and received a memory space.")
        return self.get(profile_id)

    def introduce(
        self, name: str, *, evidence: IdentityEvidence, confidence: float
    ) -> UserProfile:
        """Note who introduced themself, without storing anything they say.

        Two people may share a name, so this never reuses an existing record. Only the
        owner's name is refused.
        """
        cleaned = self._clean_name(name)
        now = _utc_now_iso()
        with self._transaction() as conn:
            self._refuse_owner_name(conn, cleaned)
            profile_id = _unique_profile_id(conn, cleaned)
            conn.execute(
                """
                INSERT INTO user_profiles (
                    profile_id, display_name, profile_type, created_at, updated_at,
                    last_active_at, memory_enabled, is_active, privacy_settings,
                    consent_state, full_name, identity_evidence, identity_confidence
                ) VALUES (?, ?, 'secondary', ?, ?, ?, 1, 1, ?, 'not_asked', ?, ?, ?)
                """,
                (
                    profile_id, cleaned, now, now, now,
                    json.dumps({PRIVACY_ALLOW_SELF_DELETE: True}),
                    cleaned if " " in cleaned else None, evidence.value, confidence,
                ),
            )
        logger.info("Somebody introduced themself for the first time.")
        return self.get(profile_id)

    @staticmethod
    def _refuse_owner_name(conn: sqlite3.Connection, name: str) -> None:
        if conn.execute(
            "SELECT 1 FROM user_profiles WHERE profile_type = 'owner' AND LOWER(display_name) = LOWER(?)",
            (name,),
        ).fetchone():
            raise ProfileError(f'"{name}" adalah nama pemilik perangkat ini.')

    def set_consent(self, profile_id: str, *, agreed: bool) -> UserProfile:
        """Store the person's own answer. Only call this with something they said."""
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE user_profiles SET consent_state = ?, consented_at = ?, updated_at = ?
                WHERE profile_id = ? AND profile_type = 'secondary'
                """,
                (
                    (ConsentState.GIVEN if agreed else ConsentState.DECLINED).value,
                    _utc_now_iso() if agreed else None, _utc_now_iso(), profile_id,
                ),
            )
        logger.info("A person answered whether they want to be remembered.")
        return self.get(profile_id)

    def set_calling_name(self, profile_id: str, name: str) -> UserProfile:
        """What a person wants to be called. Their other names stay known."""
        cleaned = self._clean_name(name)
        profile = self.get(profile_id)
        others = [n for n in profile.known_names if n.lower() != cleaned.lower()]
        with self._transaction() as conn:
            self._refuse_owner_name(conn, cleaned)
            conn.execute(
                """
                UPDATE user_profiles
                SET display_name = ?, preferred_name = ?, aliases_json = ?, updated_at = ?
                WHERE profile_id = ? AND profile_type = 'secondary'
                """,
                (cleaned, cleaned, json.dumps(others, ensure_ascii=False), _utc_now_iso(), profile_id),
            )
        return self.get(profile_id)

    def set_full_name(self, profile_id: str, name: str) -> UserProfile:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE user_profiles SET full_name = ?, updated_at = ? "
                "WHERE profile_id = ? AND profile_type = 'secondary'",
                (self._clean_name(name), _utc_now_iso(), profile_id),
            )
        return self.get(profile_id)

    def link_known_person(
        self, profile_id: str, known_person_id: str, evidence: LinkEvidence
    ) -> UserProfile:
        """This is the person the owner told about. The owner's word replaces their own."""
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE user_profiles SET known_person_id = ?, link_evidence = ?, updated_at = ?
                WHERE profile_id = ? AND profile_type = 'secondary'
                """,
                (known_person_id, evidence.value, _utc_now_iso(), profile_id),
            )
        return self.get(profile_id)

    def unlink_known_person(self, profile_id: str, known_person_ids: Sequence[str]) -> UserProfile:
        """Undo a link that turned out to be wrong, and do not suggest it again."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE user_profiles SET known_person_id = NULL, link_evidence = NULL WHERE profile_id = ?",
                (profile_id,),
            )
        return self.mark_distinct(profile_id, known_person_ids)

    def mark_distinct(self, profile_id: str, known_person_ids: Sequence[str]) -> UserProfile:
        """Remember that somebody with the same name is another person."""
        distinct = sorted({*self.get(profile_id).distinct_from, *known_person_ids})
        with self._transaction() as conn:
            conn.execute(
                "UPDATE user_profiles SET distinct_from_json = ?, updated_at = ? WHERE profile_id = ?",
                (json.dumps(distinct), _utc_now_iso(), profile_id),
            )
        return self.get(profile_id)

    def rename(self, profile_id: str, display_name: str, *, actor: UserProfile) -> UserProfile:
        if actor.profile_id != profile_id:
            self._require_owner(actor)
        if self.get(profile_id).is_guest:
            raise ProfilePermissionError("Pembicara yang belum dikenal tidak punya nama untuk diubah.")
        name = self._clean_name(display_name)
        with self._transaction() as conn:
            self._require_unique_name(conn, name, exclude_id=profile_id)
            conn.execute(
                """
                UPDATE user_profiles
                SET display_name = ?, preferred_name = ?, updated_at = ? WHERE profile_id = ?
                """,
                (name, name, _utc_now_iso(), profile_id),
            )
        return self.get(profile_id)

    def set_permissions(
        self,
        profile_id: str,
        *,
        actor: UserProfile,
        memory_enabled: Optional[bool] = None,
        is_active: Optional[bool] = None,
        allow_self_delete: Optional[bool] = None,
    ) -> UserProfile:
        """Owner control over what CASSANDRA may remember about another person."""
        self._require_owner(actor)
        target = self.get(profile_id)
        if target.profile_type != ProfileType.SECONDARY.value:
            raise ProfilePermissionError("Izin hanya dapat diatur untuk orang selain pemilik.")
        privacy = dict(target.privacy_settings)
        if allow_self_delete is not None:
            privacy[PRIVACY_ALLOW_SELF_DELETE] = bool(allow_self_delete)
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE user_profiles
                SET memory_enabled = ?, is_active = ?, privacy_settings = ?, updated_at = ?
                WHERE profile_id = ?
                """,
                (
                    int(target.memory_enabled if memory_enabled is None else memory_enabled),
                    int(target.is_active if is_active is None else is_active),
                    json.dumps(privacy),
                    _utc_now_iso(),
                    profile_id,
                ),
            )
        return self.get(profile_id)

    @staticmethod
    def sync_name_from_memory(
        conn: sqlite3.Connection, profile_id: str, name: str, *, only_if_unknown: bool
    ) -> None:
        """Keep the profile label aligned with the name its own user just confirmed."""
        guard = "AND preferred_name IS NULL" if only_if_unknown else ""
        conn.execute(
            f"""
            UPDATE user_profiles SET preferred_name = ?, display_name = ?, updated_at = ?
            WHERE profile_id = ? AND profile_type != 'guest' {guard}
              AND NOT EXISTS (
                SELECT 1 FROM user_profiles o
                WHERE o.profile_id != ? AND LOWER(o.display_name) = LOWER(?))
            """,
            (name, name, _utc_now_iso(), profile_id, profile_id, name),
        )

    def _wipe_owned_rows(self, conn: sqlite3.Connection, profile_id: str) -> int:
        removed = 0
        for fts, pk, sources in (
            ("memory_items_fts", "memory_id", (("memory_items", "memory_id"),)),
            (
                "memory_longitudinal_fts",
                "entity_id",
                (
                    ("memory_people", "person_id"),
                    ("memory_episodes", "episode_id"),
                    ("memory_threads", "thread_id"),
                ),
            ),
        ):
            if _table_exists(conn, fts):
                for table, table_pk in sources:
                    conn.execute(
                        f"DELETE FROM {fts} WHERE {pk} IN "
                        f"(SELECT {table_pk} FROM {table} WHERE profile_id = ?)",
                        (profile_id,),
                    )
        ordered = sorted(OWNED_TABLES, key=lambda t: t.parent is None)  # children first
        for name in [t.name for t in ordered] + list(_REBUILT_TABLES):
            if _table_exists(conn, name):
                removed += conn.execute(
                    f"DELETE FROM {name} WHERE profile_id = ?", (profile_id,)
                ).rowcount
        return removed

    def delete_profile_data(self, profile_id: str, *, actor: UserProfile) -> int:
        """Erase everything CASSANDRA stored for one person, but keep knowing them."""
        target = self.get(profile_id)
        if actor.profile_id == profile_id:
            if not target.may_delete_own_data:
                raise ProfilePermissionError(
                    "Pemilik belum mengizinkanmu menghapus seluruh datamu sendiri."
                )
        else:
            self._require_owner(actor)
        with self._transaction() as conn:
            removed = self._wipe_owned_rows(conn, profile_id)
            conn.execute("DELETE FROM conversation_sessions WHERE profile_id = ?", (profile_id,))
            if not target.is_owner:
                # Their own claims go with them; what the owner said about them is the owner's
                _delete_claims_of(conn, profile_id)
        logger.info("Erased %d rows owned by one profile at user request.", removed)
        return removed

    def delete_secondary(self, profile_id: str, *, actor: UserProfile) -> int:
        """Owner makes CASSANDRA forget a person together with all of their data."""
        self._require_owner(actor)
        if self.get(profile_id).profile_type != ProfileType.SECONDARY.value:
            raise ProfilePermissionError("Pemilik perangkat tidak dapat dihapus.")
        removed = self.delete_profile_data(profile_id, actor=actor)
        with self._transaction() as conn:
            conn.execute("DELETE FROM user_profiles WHERE profile_id = ?", (profile_id,))
        return removed

    def memory_stats(self, profile_id: str) -> ProfileMemoryStats:
        queries = {
            "memories": ("memory_items", "status = 'active'"),
            "people": ("memory_people", "status = 'active'"),
            "episodes": ("memory_episodes", "status != 'deleted'"),
            "ongoing_threads": ("memory_threads", "status = 'ongoing'"),
            "interaction_rules": ("interaction_rules", "1 = 1"),
            "sensitive_records": ("memory_sensitive_records", "status = 'active'"),
            "feedback_records": ("feedback_records", "1 = 1"),
        }
        counts: dict[str, int] = {}
        with self._transaction() as conn:
            for key, (table, cond) in queries.items():
                counts[key] = (
                    int(
                        conn.execute(
                            f"SELECT COUNT(*) FROM {table} WHERE profile_id = ? AND {cond}",
                            (profile_id,),
                        ).fetchone()[0]
                    )
                    if _table_exists(conn, table)
                    else 0
                )
        return ProfileMemoryStats(**counts)

    # -- conversation sessions -------------------------------------------

    def start_session(
        self,
        profile_id: str,
        speaker: Optional[ActiveSpeaker] = None,
        *,
        is_visit: bool = True,
    ) -> ConversationSession:
        """Lock a stretch of conversation to one speaker, and log that it happened.

        ``is_visit=False`` is for automated prompts, which nobody typed.
        """
        profile = self.get(profile_id)
        if not profile.is_active:
            raise ProfileNotFoundError(f"Memori {profile.display_name} sedang dinonaktifkan.")
        speaker = speaker or ActiveSpeaker.of(profile)
        session = ConversationSession(
            session_id=str(uuid.uuid4()),
            profile_id=profile.profile_id,
            profile_type=profile.profile_type,
            started_at=_utc_now_iso(),
            speaker=speaker,
        )
        if is_visit:
            with self._transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO conversation_sessions (
                        session_id, profile_id, started_at, identity_evidence, identity_confidence,
                        identity_state, speaker_name
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session.session_id, session.profile_id, session.started_at,
                        speaker.evidence.value, speaker.confidence, speaker.state.value,
                        None if speaker.is_owner else speaker.name,
                    ),
                )
                conn.execute(
                    "UPDATE user_profiles SET last_active_at = ? WHERE profile_id = ?",
                    (session.started_at, session.profile_id),
                )
        return session

    def interaction_counts(self, profile_id: str) -> tuple[int, int]:
        """Number of conversations and messages so far. Metadata only."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(turn_count), 0) FROM conversation_sessions "
                "WHERE profile_id = ? AND turn_count > 0",
                (profile_id,),
            ).fetchone()
        return int(row[0]), int(row[1])

    def record_turn(self, session: ConversationSession) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE conversation_sessions SET turn_count = turn_count + 1 "
                "WHERE session_id = ? AND profile_id = ?",
                (session.session_id, session.profile_id),
            )

    def end_session(self, session: ConversationSession, reason: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE conversation_sessions SET ended_at = ?, end_reason = ? "
                "WHERE session_id = ? AND profile_id = ? AND ended_at IS NULL",
                (_utc_now_iso(), reason, session.session_id, session.profile_id),
            )
            if session.profile_type != ProfileType.OWNER.value:  # nothing was said
                conn.execute(
                    "DELETE FROM conversation_sessions WHERE session_id = ? AND turn_count = 0",
                    (session.session_id,),
                )

    # -- visits ------------------------------------------------------------

    def note_visit(
        self,
        session: ConversationSession,
        *,
        topics: Sequence[str] = (),
        highlights: Sequence[dict[str, Any]] = (),
    ) -> None:
        """Add what a visit was about. Sentences are dropped for people who did not agree."""
        profile = self.get(session.profile_id)
        if profile.is_owner or not (topics or highlights):
            return
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT topics_json, highlights_json FROM conversation_sessions WHERE session_id = ?",
                (session.session_id,),
            ).fetchone()
            if row is None:
                return
            known = list(_json_texts(row["topics_json"]))
            known += [t for t in topics if t not in known]
            kept = json.loads(row["highlights_json"] or "[]")
            if profile.persists_memory:
                said = {h["text"] for h in kept}
                kept += [h for h in highlights if h["text"] not in said]
            conn.execute(
                "UPDATE conversation_sessions SET topics_json = ?, highlights_json = ? "
                "WHERE session_id = ?",
                (
                    json.dumps(known[:MAX_HIGHLIGHTS], ensure_ascii=False),
                    json.dumps(kept[-MAX_HIGHLIGHTS:], ensure_ascii=False),
                    session.session_id,
                ),
            )

    def forget_highlights(self, session: ConversationSession, request_id: str) -> None:
        """Take back what one message added to a visit."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT highlights_json FROM conversation_sessions WHERE session_id = ?",
                (session.session_id,),
            ).fetchone()
            if row is None or not row[0]:
                return
            kept = [h for h in json.loads(row[0]) if h.get("request_id") != request_id]
            conn.execute(
                "UPDATE conversation_sessions SET highlights_json = ? WHERE session_id = ?",
                (json.dumps(kept, ensure_ascii=False), session.session_id),
            )

    def continue_visit(self, earlier: ConversationSession, session: ConversationSession) -> None:
        """One visit, not two: the person gave a name, or agreed to be remembered."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT started_at, turn_count, topics_json FROM conversation_sessions "
                "WHERE session_id = ?",
                (earlier.session_id,),
            ).fetchone()
            if row is None:
                return
            conn.execute(
                "UPDATE conversation_sessions SET started_at = ?, turn_count = turn_count + ?, "
                "topics_json = ? WHERE session_id = ?",
                (row["started_at"], row["turn_count"], row["topics_json"], session.session_id),
            )
            conn.execute(
                "UPDATE relationship_records SET session_id = ?, "
                "person_profile_id = COALESCE(person_profile_id, ?) WHERE session_id = ? "
                "AND profile_id = (SELECT profile_id FROM user_profiles WHERE profile_type = 'owner')",
                (
                    session.session_id,
                    None if session.is_guest else session.profile_id,
                    earlier.session_id,
                ),
            )
            conn.execute(
                "DELETE FROM conversation_sessions WHERE session_id = ?", (earlier.session_id,)
            )

    def list_visits(
        self,
        *,
        actor: UserProfile,
        since: Optional[str] = None,
        until: Optional[str] = None,
        profile_id: Optional[str] = None,
        limit: int = 200,
    ) -> list[Visit]:
        """Conversations of everybody but the owner, latest first. For the owner only."""
        self._require_owner(actor)
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT s.*, p.display_name, p.profile_type FROM conversation_sessions s
                JOIN user_profiles p ON p.profile_id = s.profile_id
                WHERE p.profile_type != 'owner' AND s.turn_count > 0
                  AND s.started_at >= ? AND s.started_at < ? AND (? IS NULL OR s.profile_id = ?)
                ORDER BY s.started_at DESC LIMIT ?
                """,
                (since or "", until or "9999", profile_id, profile_id, limit),
            ).fetchall()
        return [
            Visit(
                session_id=row["session_id"],
                profile_id=row["profile_id"],
                name=row["speaker_name"] if row["profile_type"] == "guest" else row["display_name"],
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                turn_count=int(row["turn_count"]),
                evidence=row["identity_evidence"],
                confidence=row["identity_confidence"],
                identity_state=row["identity_state"],
                topics=_json_texts(row["topics_json"]),
                highlights=tuple(json.loads(row["highlights_json"] or "[]")),
            )
            for row in rows
        ]

    def told_before(self, profile_id: str, *, limit: int = 60) -> list[tuple[str, str]]:
        """(when, sentence) of what somebody told in earlier visits, oldest first.

        Their own words for their own conversation. The running conversation is the newest
        session and is left out, because the model already sees it.
        """
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT highlights_json FROM conversation_sessions WHERE profile_id = ? "
                "ORDER BY started_at DESC LIMIT 40",
                (profile_id,),
            ).fetchall()
        told = [
            (str(h.get("at", "")), str(h["text"]))
            for row in reversed(rows[1:])
            for h in json.loads(row["highlights_json"] or "[]")
        ]
        return told[-limit:]

    def delete_visit(self, session_id: str, *, actor: UserProfile) -> None:
        self._require_owner(actor)
        with self._transaction() as conn:
            conn.execute(
                "DELETE FROM conversation_sessions WHERE session_id = ? AND profile_id != ?",
                (session_id, actor.profile_id),
            )

    def prune_visits(self, *, now: Optional[datetime] = None) -> int:
        """Forget old visits of people who did not agree, and then the people themselves.

        Somebody the owner told about or confirmed stays known.
        """
        before = (
            (now or datetime.now(timezone.utc)) - timedelta(days=VISIT_RETENTION_DAYS)
        ).isoformat()
        with self._transaction() as conn:
            removed = conn.execute(
                """
                DELETE FROM conversation_sessions WHERE started_at < ? AND profile_id IN (
                    SELECT profile_id FROM user_profiles
                    WHERE profile_type = 'guest' OR COALESCE(consent_state, 'given') != 'given')
                """,
                (before,),
            ).rowcount
            gone = conn.execute(
                """
                SELECT profile_id FROM user_profiles p
                WHERE profile_type = 'secondary' AND COALESCE(consent_state, 'given') != 'given'
                  AND known_person_id IS NULL AND COALESCE(last_active_at, created_at) < ?
                  AND NOT EXISTS (
                    SELECT 1 FROM conversation_sessions s WHERE s.profile_id = p.profile_id)
                """,
                (before,),
            ).fetchall()
            for (profile_id,) in gone:
                _delete_claims_of(conn, profile_id)
                conn.execute("DELETE FROM user_profiles WHERE profile_id = ?", (profile_id,))
        return int(removed)

    # -- ownership review -------------------------------------------------

    def list_ownership_reviews(self, *, actor: UserProfile) -> list[OwnershipReview]:
        self._require_owner(actor)
        with self._transaction() as conn:
            # The user may have deleted a flagged record elsewhere; nothing is left to decide.
            for table in OWNED_TABLES:
                if table.text_columns and _table_exists(conn, table.name):
                    conn.execute(
                        f"""
                        UPDATE profile_ownership_review SET status = 'deleted', resolved_at = ?
                        WHERE status = 'pending' AND table_name = ?
                          AND record_id NOT IN (SELECT {table.pk} FROM {table.name})
                        """,
                        (_utc_now_iso(), table.name),
                    )
            rows = conn.execute(
                "SELECT * FROM profile_ownership_review WHERE status = 'pending' ORDER BY created_at"
            ).fetchall()
        return [
            OwnershipReview(**{k: row[k] for k in OwnershipReview.__dataclass_fields__})
            for row in rows
        ]

    def preview_ownership_review(self, review: OwnershipReview, *, actor: UserProfile) -> str:
        """Text of a flagged record, shown so the owner can tell whose it is."""
        self._require_owner(actor)
        table = self._review_table(review)
        with self._transaction() as conn:
            row = conn.execute(
                f"SELECT {', '.join(table.text_columns)} FROM {table.name} WHERE {table.pk} = ?",
                (review.record_id,),
            ).fetchone()
        return " ".join(str(v or "") for v in tuple(row)) if row is not None else ""

    @staticmethod
    def _review_table(review: OwnershipReview) -> _OwnedTable:
        return next(t for t in OWNED_TABLES if t.name == review.table_name)

    def resolve_ownership_review(
        self,
        review: OwnershipReview,
        *,
        actor: UserProfile,
        assign_to: Optional[str],
    ) -> None:
        """Assign a flagged record to a profile, or delete it when ``assign_to`` is None."""
        self._require_owner(actor)
        table = self._review_table(review)
        if assign_to is not None:
            if self.get(assign_to).is_guest:
                raise ProfilePermissionError("Data harus menjadi milik seseorang.")
            if not review.is_quarantined and assign_to != review.provisional_profile_id:
                raise ProfilePermissionError(
                    "Data yang sudah menjadi milik pemilik tidak dapat dipindahkan ke orang lain."
                )
        children = [t for t in OWNED_TABLES if t.parent and t.parent[1] == table.name]
        with self._transaction() as conn:
            if assign_to is None:
                for child in children:
                    conn.execute(
                        f"DELETE FROM {child.name} WHERE {child.parent[0]} = ?", (review.record_id,)
                    )
                conn.execute(
                    f"DELETE FROM {table.name} WHERE {table.pk} = ?", (review.record_id,)
                )
                if _table_exists(conn, "memory_longitudinal_fts"):
                    conn.execute(
                        "DELETE FROM memory_longitudinal_fts WHERE entity_id = ?",
                        (review.record_id,),
                    )
            elif review.is_quarantined:
                if table.name == "memory_episodes" and assign_to != actor.profile_id:
                    # Links point at the owner's people and threads; they must not travel along.
                    conn.execute(
                        "DELETE FROM memory_episode_people WHERE episode_id = ?", (review.record_id,)
                    )
                    conn.execute(
                        "UPDATE memory_episodes SET linked_thread_id = NULL WHERE episode_id = ?",
                        (review.record_id,),
                    )
                if table.name == "memory_threads" and assign_to != actor.profile_id:
                    conn.execute(
                        "UPDATE memory_threads SET people_ids_json = '[]' WHERE thread_id = ?",
                        (review.record_id,),
                    )
                conn.execute(
                    f"UPDATE {table.name} SET profile_id = ? WHERE {table.pk} = ?",
                    (assign_to, review.record_id),
                )
                for child in children:
                    conn.execute(
                        f"UPDATE {child.name} SET profile_id = ? WHERE {child.parent[0]} = ?",
                        (assign_to, review.record_id),
                    )
            conn.execute(
                """
                UPDATE profile_ownership_review
                SET status = ?, resolved_profile_id = ?, resolved_at = ? WHERE review_id = ?
                """,
                (
                    "assigned" if assign_to else "deleted",
                    assign_to,
                    _utc_now_iso(),
                    review.review_id,
                ),
            )

