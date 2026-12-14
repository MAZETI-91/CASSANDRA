"""Where the owner's relationships with other people are known from (M5.6.2).

Two voices tell about a relationship and they do not weigh the same. Somebody who says
"aku pacarnya Aris" makes a claim, which stays one until the owner confirms it. What the
owner says is the current fact. Earlier states are closed with a date, never overwritten.

The owner's present fact about a person lives in ``memory_people``, as before. The table
``relationship_records`` adds who said it, when it held, and what became of claims. All
of it belongs to the owner's space, also what others claimed.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterator, Optional

from continual_learning.user_profiles import LinkEvidence, UserProfile, name_tokens

# "Kenalan" and "Lainnya" are what a contact gets when nothing was said about it
UNSPECIFIED_RELATIONSHIPS = frozenset({"acquaintance", "other"})

_FAMILY = frozenset({"mother", "father", "parent", "sibling", "family"})
_FRIENDS = frozenset({"best_friend", "friend", "classmate", "colleague"})


class RelationshipStatus(str, Enum):
    UNKNOWN = "UNKNOWN"  # nothing recorded
    SELF_CLAIMED = "SELF_CLAIMED"
    OWNER_CONFIRMED = "OWNER_CONFIRMED"
    OWNER_CORRECTED = "OWNER_CORRECTED"
    DISPUTED = "DISPUTED"
    OUTDATED = "OUTDATED"


_OWNER_VERIFIED = (RelationshipStatus.OWNER_CONFIRMED, RelationshipStatus.OWNER_CORRECTED)
_OWNER_VERIFIED_VALUES = tuple(s.value for s in _OWNER_VERIFIED)


@dataclass(frozen=True)
class RelationshipRecord:
    record_id: str
    person_profile_id: Optional[str]
    known_person_id: Optional[str]
    relationship: str
    status: RelationshipStatus
    source: str  # "owner" or "person"
    source_name: Optional[str]
    session_id: Optional[str]
    statement: Optional[str]
    note: Optional[str]
    valid_from: str
    valid_until: Optional[str]
    verified_at: Optional[str]

    @property
    def is_current(self) -> bool:
        return self.valid_until is None


@dataclass(frozen=True)
class RelationshipState:
    """What can be said about one person's relationship with the owner right now."""

    verified: Optional[str] = None  # the owner's word, about this very person
    verified_status: RelationshipStatus = RelationshipStatus.UNKNOWN
    claim: Optional[RelationshipRecord] = None  # still waiting for the owner
    # The owner's word about a contact this person says to be
    contact_relationship: Optional[str] = None

    @property
    def relationship(self) -> Optional[str]:
        return self.verified or (self.claim.relationship if self.claim else None)

    @property
    def status(self) -> RelationshipStatus:
        if self.verified:
            return self.verified_status
        return self.claim.status if self.claim else RelationshipStatus.UNKNOWN


def relationships_agree(one: str, other: str) -> bool:
    """Whether two descriptions can both be true, such as "teman" and "teman kampus"."""
    if one == other:
        return True
    pair = {one, other}
    if "family" in pair or "parent" in pair:
        return pair <= _FAMILY and pair != {"parent", "sibling"}
    return pair <= _FRIENDS or ("acquaintance" in pair and pair <= _FRIENDS | {"acquaintance"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record(row: sqlite3.Row) -> RelationshipRecord:
    return RelationshipRecord(
        record_id=row["record_id"],
        person_profile_id=row["person_profile_id"],
        known_person_id=row["known_person_id"],
        relationship=row["relationship_type"],
        status=RelationshipStatus(row["verification_status"]),
        source=row["source"],
        source_name=row["source_name"],
        session_id=row["session_id"],
        statement=row["statement"],
        note=row["note"],
        valid_from=row["valid_from"],
        valid_until=row["valid_until"],
        verified_at=row["verified_at"],
    )


# ----------------------------------------------------------------------
# Statements: shared by this module and the owner's list of people
# ----------------------------------------------------------------------


def _records_of(
    conn: sqlite3.Connection,
    *,
    profile_id: Optional[str] = None,
    contact_id: Optional[str] = None,
    open_only: bool = False,
) -> list[RelationshipRecord]:
    open_sql = "AND valid_until IS NULL" if open_only else ""
    rows = conn.execute(
        f"""
        SELECT * FROM relationship_records
        WHERE profile_id = active_profile() {open_sql}
          AND ((? IS NOT NULL AND person_profile_id = ?) OR (? IS NOT NULL AND known_person_id = ?))
        ORDER BY valid_from DESC, updated_at DESC
        """,
        (profile_id, profile_id, contact_id, contact_id),
    ).fetchall()
    return [_record(r) for r in rows]


def _insert(
    conn: sqlite3.Connection,
    *,
    relationship: str,
    status: RelationshipStatus,
    source: str,
    valid_from: str,
    now: str,
    person_profile_id: Optional[str] = None,
    known_person_id: Optional[str] = None,
    source_name: Optional[str] = None,
    session_id: Optional[str] = None,
    statement: Optional[str] = None,
    note: Optional[str] = None,
    valid_until: Optional[str] = None,
) -> str:
    record_id = str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO relationship_records (
            record_id, profile_id, person_profile_id, known_person_id, relationship_type,
            verification_status, source, source_name, session_id, statement, note,
            valid_from, valid_until, verified_at, updated_at
        ) VALUES (?, active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record_id, person_profile_id, known_person_id, relationship, status.value, source,
            source_name, session_id, (statement or None) and statement[:300], note, valid_from,
            valid_until, now if status in _OWNER_VERIFIED else None, now,
        ),
    )
    return record_id


def _settle(
    conn: sqlite3.Connection,
    record: RelationshipRecord,
    status: RelationshipStatus,
    now: str,
    *,
    note: Optional[str] = None,
    contact_id: Optional[str] = None,
) -> None:
    """Change the status of a record. Everything but a confirmation also closes it."""
    confirmed = status in _OWNER_VERIFIED
    conn.execute(
        """
        UPDATE relationship_records
        SET verification_status = ?, valid_until = ?, verified_at = ?, updated_at = ?,
            note = COALESCE(?, note), known_person_id = COALESCE(?, known_person_id)
        WHERE profile_id = active_profile() AND record_id = ?
        """,
        (
            status.value, None if confirmed else now, now if confirmed else record.verified_at,
            now, note, contact_id, record.record_id,
        ),
    )


def note_owner_relationship(
    conn: sqlite3.Connection,
    *,
    contact_id: str,
    previous: Optional[str],
    known_since: str,
    current: str,
    now: str,
    used_device: bool,
) -> None:
    """Follow a change in the owner's list of people. Saying the same again adds nothing.

    ``used_device`` is False when the owner is recognised only by a typed name; such a
    statement is kept as a claim that still has to be confirmed.
    """
    if current in UNSPECIFIED_RELATIONSHIPS and previous in (None, current):
        return
    owner = conn.execute(
        "SELECT preferred_name FROM user_profiles "
        "WHERE profile_id = active_profile() AND profile_type = 'owner'"
    ).fetchone()
    if owner is None:
        return  # other people's contacts say nothing about the owner
    linked = conn.execute(
        "SELECT profile_id FROM user_profiles WHERE known_person_id = ? AND link_evidence = ?",
        (contact_id, LinkEvidence.OWNER.value),
    ).fetchone()
    records = _records_of(
        conn, profile_id=linked[0] if linked else None, contact_id=contact_id, open_only=True
    )
    facts = [r for r in records if r.status in _OWNER_VERIFIED]
    claims = [r for r in records if r.status not in _OWNER_VERIFIED]

    if not used_device:
        if not any(r.relationship == current for r in records):
            _insert(
                conn, known_person_id=contact_id, relationship=current,
                status=RelationshipStatus.SELF_CLAIMED, source="owner", source_name=owner[0],
                valid_from=now, now=now, note="Pemilik saat itu dikenali hanya dari nama yang diketik.",
            )
        return

    confirmed = changed = False
    for claim in claims:
        if claim.relationship == current:
            _settle(conn, claim, RelationshipStatus.OWNER_CONFIRMED, now, contact_id=contact_id)
            confirmed = True
        elif relationships_agree(claim.relationship, current):
            _settle(conn, claim, RelationshipStatus.OUTDATED, now, note="Diperjelas oleh pemilik.")
        else:
            _settle(conn, claim, RelationshipStatus.DISPUTED, now, note="Tidak dibenarkan pemilik.")
            changed = True

    same = [f for f in facts if f.relationship == current]
    for fact in facts:
        if fact in same:
            _settle(conn, fact, fact.status, now)
        else:
            _settle(conn, fact, RelationshipStatus.OUTDATED, now, note="Diperbarui oleh pemilik.")
    changed = changed or any(f.relationship != current for f in facts)
    if not facts and previous not in (None, current, *UNSPECIFIED_RELATIONSHIPS):
        changed = True
        _insert(
            conn, known_person_id=contact_id, relationship=str(previous),
            status=RelationshipStatus.OUTDATED, source="owner", source_name=owner[0],
            valid_from=known_since, valid_until=now, now=now, note="Diperbarui oleh pemilik.",
        )
    if not same and not confirmed:
        _insert(
            conn, known_person_id=contact_id, relationship=current,
            status=RelationshipStatus.OWNER_CORRECTED if changed else RelationshipStatus.OWNER_CONFIRMED,
            source="owner", source_name=owner[0],
            valid_from=known_since if previous == current else now, now=now,
        )


def open_owner_relationship_snapshot(
    conn: sqlite3.Connection, contact_id: str
) -> list[dict[str, Optional[str]]]:
    """Snapshot open relationship records for ``contact_id`` so a failed turn can restore them."""
    rows = conn.execute(
        """
        SELECT record_id, verification_status, note FROM relationship_records
        WHERE profile_id = active_profile() AND known_person_id = ? AND valid_until IS NULL
        """,
        (contact_id,),
    ).fetchall()
    return [
        {
            "record_id": str(r["record_id"]),
            "verification_status": str(r["verification_status"]),
            "note": r["note"],
        }
        for r in rows
    ]


def undo_owner_relationship(
    conn: sqlite3.Connection,
    *,
    contact_id: str,
    changed_at: str,
    prev_records: list[dict[str, Optional[str]]],
    now: str,
) -> None:
    """Undo an owner relationship transition recorded at ``changed_at``."""
    conn.execute(
        """
        DELETE FROM relationship_records
        WHERE profile_id = active_profile() AND known_person_id = ?
          AND source = 'owner' AND valid_from = ?
        """,
        (contact_id, changed_at),
    )
    for prev in prev_records:
        rec_id = prev.get("record_id")
        prev_status = prev.get("verification_status")
        if not rec_id or not prev_status:
            continue
        conn.execute(
            """
            UPDATE relationship_records
            SET verification_status = ?, valid_until = NULL, note = ?, updated_at = ?
            WHERE profile_id = active_profile() AND record_id = ?
            """,
            (prev_status, prev.get("note"), now, rec_id),
        )


def forget_contact(conn: sqlite3.Connection, contact_id: str) -> None:
    """The owner deleted somebody from their list. What that person claimed is theirs."""
    conn.execute(
        "DELETE FROM relationship_records "
        "WHERE profile_id = active_profile() AND known_person_id = ? AND source = 'owner'",
        (contact_id,),
    )
    conn.execute(
        "DELETE FROM relationship_records WHERE profile_id = active_profile() "
        "AND known_person_id = ? AND verification_status != 'SELF_CLAIMED'",
        (contact_id,),
    )
    conn.execute(
        "UPDATE user_profiles SET known_person_id = NULL, link_evidence = NULL "
        "WHERE known_person_id = ?",
        (contact_id,),
    )


def move_contact(conn: sqlite3.Connection, from_contact: str, to_contact: str) -> None:
    """Two entries of the owner's list turned out to be one person."""
    conn.execute(
        "UPDATE relationship_records SET known_person_id = ? "
        "WHERE profile_id = active_profile() AND known_person_id = ?",
        (to_contact, from_contact),
    )
    conn.execute(
        "UPDATE user_profiles SET known_person_id = ? WHERE known_person_id = ?",
        (to_contact, from_contact),
    )


# ----------------------------------------------------------------------
# Claims, confirmations, and what is known
# ----------------------------------------------------------------------


class SocialMemory:
    """Relationship records of the owner, for callers that act for either side."""

    def __init__(self, memory_manager: Any) -> None:
        self._manager = memory_manager
        self._profiles = memory_manager.profiles

    @contextmanager
    def _owner_space(self) -> Iterator[None]:
        """The owner's space, keeping how the owner was recognised when they are talking."""
        context = self._manager.profile_context
        owner_id = self._profiles.get_owner().profile_id
        speaker = context.speaker if context.active_profile_id == owner_id else None
        with context.bound(owner_id, speaker):
            yield

    @contextmanager
    def _records(self) -> Iterator[sqlite3.Connection]:
        with self._owner_space(), self._manager._transaction() as conn:
            yield conn

    # -- the other person's side -----------------------------------------

    def claim(
        self,
        relationship: str,
        *,
        profile: Optional[UserProfile],
        name: Optional[str],
        session_id: Optional[str],
        statement: str,
    ) -> RelationshipStatus:
        """Note what somebody says they are to the owner. Never verifies anything."""
        now = _now()
        person_id = profile.profile_id if profile is not None else None
        state = self.state(profile) if profile is not None else RelationshipState()
        if state.verified and relationships_agree(state.verified, relationship):
            return state.verified_status
        status = RelationshipStatus.DISPUTED if state.verified else RelationshipStatus.SELF_CLAIMED
        with self._records() as conn:
            rows = conn.execute(
                """
                SELECT * FROM relationship_records
                WHERE profile_id = active_profile() AND source = 'person' AND valid_until IS NULL
                  AND verification_status IN ('SELF_CLAIMED', 'DISPUTED')
                  AND (person_profile_id = ? OR (person_profile_id IS NULL AND session_id = ?))
                """,
                (person_id, session_id),
            ).fetchall()
            for earlier in map(_record, rows):
                if earlier.relationship == relationship:
                    conn.execute(
                        "UPDATE relationship_records SET updated_at = ?, verification_status = ? "
                        "WHERE profile_id = active_profile() AND record_id = ?",
                        (now, status.value, earlier.record_id),
                    )
                    return status
                _settle(
                    conn, earlier, RelationshipStatus.OUTDATED, now,
                    note="Diganti oleh ucapan orangnya sendiri.",
                )
            _insert(
                conn, person_profile_id=person_id, relationship=relationship, status=status,
                source="person", source_name=name, session_id=session_id, statement=statement,
                valid_from=now, now=now,
            )
        return status

    def withdraw(self, relationship: str, *, profile_id: str) -> None:
        """Somebody takes back what they claimed about themself."""
        with self._records() as conn:
            for record in _records_of(conn, profile_id=profile_id, open_only=True):
                if record.status not in _OWNER_VERIFIED and record.relationship == relationship:
                    _settle(
                        conn, record, RelationshipStatus.OUTDATED, _now(),
                        note="Ditarik oleh orangnya sendiri.",
                    )

    # -- the owner's side --------------------------------------------------

    def owner_states(
        self,
        profile: UserProfile,
        relationship: Optional[str],
        *,
        actor: UserProfile,
        denied: Optional[str] = None,
        ended: bool = False,
        statement: str = "",
        session_id: Optional[str] = None,
    ) -> RelationshipState:
        """The owner says who somebody is, which outranks every claim.

        ``denied`` is a relationship the owner rejects; with ``ended`` it was true before.
        Call only for an owner who used the device (``SpeakerPermissions.administer``).
        """
        self._profiles._require_owner(actor)
        contact_id = self._contact_of(profile)
        now = _now()
        if denied:
            with self._records() as conn:
                for record in _records_of(conn, profile_id=profile.profile_id, open_only=True):
                    if record.status in _OWNER_VERIFIED or not relationships_agree(
                        record.relationship, denied
                    ):
                        continue
                    _settle(
                        conn, record,
                        RelationshipStatus.OUTDATED if ended else RelationshipStatus.DISPUTED, now,
                        note="Menurut pemilik sudah tidak berlaku." if ended else "Tidak dibenarkan pemilik.",
                        contact_id=contact_id,
                    )
        with self._owner_space():
            store = self._manager.longitudinal
            contact = store.get_person(contact_id)
            known = contact.relationship_to_user if contact else None
            if relationship is None and denied:
                if denied == "partner" and ended:
                    relationship = "ex_partner"
                elif known and known == denied:
                    relationship = "other"
            if relationship is not None:
                store.update_person(
                    contact_id, relationship_to_user=relationship, note="owner_statement"
                )
                with self._manager._transaction() as conn:
                    conn.execute(
                        f"""
                        UPDATE relationship_records
                        SET statement = CASE WHEN source = 'owner' THEN ? ELSE statement END,
                            session_id = CASE WHEN source = 'owner' THEN ? ELSE session_id END,
                            verification_status = CASE WHEN ? THEN 'OWNER_CORRECTED'
                                                       ELSE verification_status END
                        WHERE profile_id = active_profile() AND known_person_id = ?
                          AND valid_until IS NULL
                          AND verification_status IN ({','.join('?' * len(_OWNER_VERIFIED_VALUES))})
                        """,
                        (
                            statement[:300] or None, session_id, bool(denied), contact_id,
                            *_OWNER_VERIFIED_VALUES,
                        ),
                    )
        return self.state(self._profiles.get(profile.profile_id))

    def owner_separates(self, profile: UserProfile, *, actor: UserProfile) -> None:
        """The owner says this is not the person from their list."""
        self._profiles._require_owner(actor)
        contact_ids = {c.person_id for c in self._same_named(profile)}
        if profile.known_person_id:
            contact_ids.add(profile.known_person_id)
        self._profiles.unlink_known_person(profile.profile_id, sorted(contact_ids))

    def _same_named(self, profile: UserProfile) -> list[Any]:
        taken = {
            p.known_person_id
            for p in (*self._profiles.list_profiles(include_inactive=True), *self._profiles.list_visitors())
            if p.profile_id != profile.profile_id
        }
        with self._owner_space():
            contacts = self._manager.longitudinal.list_people(status="active", limit=200)
        return [
            c
            for c in contacts
            if name_tokens(*c.all_names) & name_tokens(*profile.known_names)
            and c.person_id not in taken
            and c.person_id not in profile.distinct_from
        ]

    def _contact_of(self, profile: UserProfile) -> str:
        """The owner's entry for this person, made if there is none yet."""
        with self._owner_space():
            store = self._manager.longitudinal
            contact = store.get_person(profile.known_person_id) if profile.known_person_id else None
            if contact is None or contact.status != "active":
                same = self._same_named(profile)
                if len(same) == 1:
                    contact = same[0]
                else:
                    everybody = store.list_people(status="active", limit=200)
                    contact, _ = store.upsert_person(
                        canonical_name=profile.full_name or profile.display_name,
                        preferred_reference=profile.display_name,
                        aliases=profile.known_names,
                        alias_source="introduced_themself",
                        separate_from=[c.person_id for c in everybody],
                    )
        self._profiles.link_known_person(profile.profile_id, contact.person_id, LinkEvidence.OWNER)
        return str(contact.person_id)

    # -- reading -------------------------------------------------------------

    def state(self, profile: UserProfile) -> RelationshipState:
        by_owner = profile.link_evidence == LinkEvidence.OWNER.value
        with self._records() as conn:
            about_contact, about_status = None, RelationshipStatus.UNKNOWN
            if profile.known_person_id:
                about_contact, about_status = _owner_fact(conn, profile.known_person_id)
            records = _records_of(conn, profile_id=profile.profile_id, open_only=True)
        claim = next((r for r in records if r.status not in _OWNER_VERIFIED), None)
        if by_owner and about_contact:
            return RelationshipState(about_contact, about_status, claim)
        return RelationshipState(claim=claim, contact_relationship=about_contact)

    def about_contact(self, contact_id: str) -> tuple[RelationshipStatus, Optional[RelationshipRecord]]:
        """How certain the relationship with somebody from the owner's list is, and who told it.

        The record is None when the owner told it before records were kept.
        """
        with self._records() as conn:
            records = _records_of(conn, contact_id=contact_id, open_only=True)
            record = next((r for r in records if r.status in _OWNER_VERIFIED), None) or next(iter(records), None)
            return (record.status, record) if record else (_owner_fact(conn, contact_id)[1], None)

    def claims_in_session(self, session_id: str) -> list[RelationshipRecord]:
        """Claims of somebody without a record of their own."""
        with self._records() as conn:
            rows = conn.execute(
                "SELECT * FROM relationship_records WHERE profile_id = active_profile() "
                "AND session_id = ? AND source = 'person' AND valid_until IS NULL",
                (session_id,),
            ).fetchall()
        return [_record(r) for r in rows]

    def history(
        self, *, profile: Optional[UserProfile] = None, contact_id: Optional[str] = None
    ) -> list[RelationshipRecord]:
        """Everything recorded about one person's relationship, latest first."""
        if profile is not None and contact_id is None:
            contact_id = profile.known_person_id
        with self._records() as conn:
            return _records_of(
                conn, profile_id=profile.profile_id if profile else None, contact_id=contact_id
            )

    def delete_record(self, record_id: str, *, actor: UserProfile) -> None:
        self._profiles._require_owner(actor)
        with self._records() as conn:
            conn.execute(
                "DELETE FROM relationship_records WHERE profile_id = active_profile() AND record_id = ?",
                (record_id,),
            )


def _owner_fact(
    conn: sqlite3.Connection, contact_id: str
) -> tuple[Optional[str], RelationshipStatus]:
    for record in _records_of(conn, contact_id=contact_id, open_only=True):
        if record.status in _OWNER_VERIFIED:
            return record.relationship, record.status
    # Told before records existed: the owner said it, so it counts as their word
    row = conn.execute(
        "SELECT relationship_to_user FROM memory_people "
        "WHERE profile_id = active_profile() AND person_id = ? AND status = 'active'",
        (contact_id,),
    ).fetchone()
    if row is None or row[0] in UNSPECIFIED_RELATIONSHIPS:
        return None, RelationshipStatus.UNKNOWN
    return str(row[0]), RelationshipStatus.OWNER_CONFIRMED
