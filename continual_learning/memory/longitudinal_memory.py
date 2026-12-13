"""Longitudinal Personal Memory Store for CASSANDRA (M5.2).

Extends the local-first SQLite memory subsystem (``data/cassandra.db``) with
structured, relational, and privacy-tiered memory tables while preserving 100%
of existing M4.2 ``memory_items`` data:

1. Structured Profile Identity & Communication Preferences
   - Clean separation of ``profile.full_name`` vs ``profile.preferred_name``
   - Addressing helpers that NEVER default to a user's full legal name
   - Flexible pronoun/register style support (``aku-kamu``, ``gue-lo``,
     ``saya-Anda``, ``name_based``, ``neutral``, ``auto_mirror``)

2. People & Relationship Memory (``memory_people``)
   - Canonical names, nicknames/aliases, relationship roles, status,
     relationship transition history (e.g. ``partner`` -> ``ex_partner``),
     same-name disambiguators, and safe duplicate merging
   - Reference resolution for names, aliases, relationship labels, and pronouns
     (``"dia"``, ``"orang itu"``) with explicit ambiguity detection

3. Episodic Memory (``memory_episodes`` + ``memory_episode_people``)
   - Concise structured summaries of user-shared stories, episode-scoped
     explicit feelings (never permanent psychological traits), unresolved
     context, story corrections, and resolution tracking

4. Ongoing Conversation Threads (``memory_threads``)
   - Cross-session continuity with ``already_explained`` tracking (prevents
     repeating answered questions), greeting-safety filtering, resolution
     archival, and stale-thread retirement to searchable ``historical`` status

5. Sensitive Memory & Address Protection (``memory_sensitive_records``)
   - Explicit-request-only storage for home addresses / precise locations
   - OS-backed Windows DPAPI encryption at rest (fail-closed; never plaintext)
   - Strict policy block against passwords, PINs, API keys, financial secrets,
     and third-party PII
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Collection, Optional, Sequence

from continual_learning.memory.fact_records import PersonFact, PersonFacts
from continual_learning.memory.name_provenance import (
    InfoSource,
    NameLedger,
    PersonNames,
    StatedNames,
    info_source,
)
from continual_learning.social_memory import (
    UNSPECIFIED_RELATIONSHIPS,
    forget_contact,
    move_contact,
    note_owner_relationship,
    open_owner_relationship_snapshot,
    undo_owner_relationship,
)
from continual_learning.memory.memory_policy import (
    MemoryCategory,
    MemoryPolicy,
    MemoryStatus,
)
from continual_learning.memory.sensitive_crypto import (
    LocalSensitiveVault,
    SensitiveCryptoUnavailableError,
)
from core.person_facts import FactStatement, topic_of
from core.person_names import NameKind, is_part_of_name, who_is_named

if TYPE_CHECKING:
    from continual_learning.memory.memory_manager import MemoryManager

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+")

VALID_RELATIONSHIPS: frozenset[str] = frozenset(
    {
        "partner",
        "ex_partner",
        "mother",
        "father",
        "parent",
        "sibling",
        "family",
        "best_friend",
        "friend",
        "classmate",
        "colleague",
        "lecturer",
        "mentor",
        "acquaintance",
        "other",
    }
)

VALID_PRONOUN_STYLES: frozenset[str] = frozenset(
    {
        "aku-kamu",
        "gue-lo",
        "saya-Anda",
        "name_based",
        "neutral",
        "auto_mirror",
    }
)

VALID_SENSITIVE_RECORD_TYPES: frozenset[str] = frozenset(
    {
        "home_address",
        "precise_location",
        "phone_number",
        "personal_note",
    }
)

# Topics that must NEVER be surfaced proactively in a session-opening greeting
GREETING_SENSITIVE_TOPICS: frozenset[str] = frozenset(
    {
        "relationship_conflict",
        "conflict",
        "breakup",
        "ex_partner",
        "family_conflict",
        "health",
        "medical",
        "private_address",
        "sensitive",
        "grief",
    }
)

_GREETING_SENSITIVE_TEXT_RE = re.compile(
    r"\b(mantan|ex[\s_-]?partner|putus|bertengkar|berantem|debat|konflik|cekcok"
    r"|marahan|sakit\s+keras|alamat\s+rumah|jl\.|jalan\s+\w+\s+no\.?)\b",
    re.IGNORECASE,
)

# Third-party PII guard (addresses, phone numbers) so third-party context stays minimal
_THIRD_PARTY_PII_RE = re.compile(
    r"(\b(?:jl\.?|jalan)\s+[A-Za-z0-9.\- ]{3,}\s*(?:no\.?\s*\d+|rt\s*\d+|rw\s*\d+)\b"
    r"|\b(?:\+62|62|0)8\d{7,12}\b"
    r"|\b\d{3}[-.\s]\d{3,4}[-.\s]\d{4}\b)",
    re.IGNORECASE,
)

# Relationship transition pairs that represent the SAME person evolving over time
_COMPATIBLE_TRANSITIONS: set[tuple[str, str]] = {
    ("partner", "ex_partner"),
    ("ex_partner", "partner"),
    ("partner", "friend"),
    ("ex_partner", "friend"),
    ("partner", "best_friend"),
    ("ex_partner", "best_friend"),
    ("friend", "partner"),
    ("friend", "best_friend"),
    ("friend", "ex_partner"),
    ("best_friend", "partner"),
    ("best_friend", "friend"),
    ("classmate", "friend"),
    ("classmate", "best_friend"),
    ("classmate", "partner"),
    ("colleague", "friend"),
    ("colleague", "partner"),
    ("acquaintance", "friend"),
    ("acquaintance", "classmate"),
    ("acquaintance", "colleague"),
    ("acquaintance", "partner"),
    ("other", "friend"),
    ("other", "partner"),
    ("other", "ex_partner"),
    ("other", "classmate"),
    ("other", "colleague"),
    ("other", "family"),
}

# One person usually has one of these, so a shorter or fuller name still means the same person
_ONE_OF_A_KIND = frozenset({"partner", "mother", "father"})

# Indonesian & English relationship label lookup map
_RELATIONSHIP_QUERY_MAP: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"\b(mantan(?:\s+pacar)?(?:ku|saya)?|ex(?:\s+partner|\s+girlfriend|\s+boyfriend)?)\b", re.IGNORECASE),
        ("ex_partner",),
    ),
    (
        re.compile(r"\b(pacar(?:ku|saya)?|pasangan(?:ku|saya)?|cewekku|cowokku|my\s+(?:partner|girlfriend|boyfriend))\b", re.IGNORECASE),
        ("partner",),
    ),
    (
        re.compile(r"\b(ibu(?:ku|saya)?|mama(?:ku|saya)?|bunda(?:ku)?|my\s+mom|my\s+mother)\b", re.IGNORECASE),
        ("mother", "parent"),
    ),
    (
        re.compile(r"\b(ayah(?:ku|saya)?|bapak(?:ku|saya)?|papa(?:ku|saya)?|my\s+dad|my\s+father)\b", re.IGNORECASE),
        ("father", "parent"),
    ),
    (
        re.compile(r"\b(orang\s+tua(?:ku|saya)?|ortu(?:ku)?|my\s+parents?)\b", re.IGNORECASE),
        ("parent", "mother", "father"),
    ),
    (
        re.compile(r"\b(kakak(?:ku|saya)?|adik(?:ku|saya)?|adek(?:ku)?|saudara(?:ku)?|my\s+(?:brother|sister|sibling))\b", re.IGNORECASE),
        ("sibling",),
    ),
    (
        re.compile(r"\b(sahabat(?:ku|saya)?|best\s+friend)\b", re.IGNORECASE),
        ("best_friend", "friend"),
    ),
    (
        re.compile(r"\b(teman\s+(?:kampus|kuliah|sekelas|kelas)(?:ku|saya)?|classmate)\b", re.IGNORECASE),
        ("classmate",),
    ),
    (
        re.compile(r"\b(rekan\s+kerja(?:ku|saya)?|teman\s+(?:kerja|kantor)(?:ku|saya)?|colleague|coworker)\b", re.IGNORECASE),
        ("colleague",),
    ),
    (
        re.compile(r"\b(dosen(?:ku|saya)?|lecturer|professor)\b", re.IGNORECASE),
        ("lecturer",),
    ),
    (
        re.compile(r"\b(mentor(?:ku|saya)?)\b", re.IGNORECASE),
        ("mentor",),
    ),
    (
        re.compile(r"\b(teman(?:ku|saya)?|temen(?:ku|gue)?|my\s+friend)\b", re.IGNORECASE),
        ("friend", "best_friend", "classmate"),
    ),
)

_PRONOUN_REF_RE = re.compile(
    r"\b(?:dia|beliau|orang\s+itu|orang\s+yang\s+sama|orangnya|si\s+dia|doi|mereka|him|her|them|"
    r"(?:me)?manggilnya|panggilnya|kupanggil|dipanggil(?:nya)?|panggilannya|"
    r"rumahnya|keluarganya|orang\s*tuanya|temannya|pacarnya)\b",
    re.IGNORECASE,
)

RELATIONSHIP_DISPLAY_ID: dict[str, str] = {
    "partner": "Pasangan / Pacar",
    "ex_partner": "Mantan Pasangan",
    "mother": "Ibu",
    "father": "Ayah",
    "parent": "Orang Tua",
    "sibling": "Saudara",
    "family": "Keluarga",
    "best_friend": "Sahabat",
    "friend": "Teman",
    "classmate": "Teman Kampus / Kuliah",
    "colleague": "Rekan Kerja",
    "lecturer": "Dosen",
    "mentor": "Mentor",
    "acquaintance": "Kenalan",
    "other": "Lainnya",
}


def _utc_now_iso(now_utc: Optional[datetime] = None) -> str:
    dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
    return dt.isoformat(timespec="microseconds")


def _clean_text(text: Optional[str], max_len: int = 360) -> str:
    cleaned = _WS_RE.sub(" ", (text or "").strip())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _norm_key(text: Optional[str]) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def _safe_json_list(raw: Any) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError, json.JSONDecodeError):
        return []


def _safe_json_dict(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "yang", "dan", "atau", "di", "ke", "dari", "untuk", "dengan", "pada",
        "ini", "itu", "ada", "aku", "saya", "kamu", "kita", "mereka", "dia",
        "tadi", "hari", "baru", "saja", "aja", "lagi", "sudah", "udah", "belum",
        "juga", "tapi", "tetapi", "karena", "jadi", "kalau", "jika", "sama",
        "bisa", "mau", "ingin", "apa", "siapa", "mana", "kapan", "kenapa",
        "tolong", "coba", "dong", "nih", "ya", "yah", "kok", "banget", "sih",
        "the", "and", "for", "with", "that", "this", "what", "how", "are", "you",
    }
)


def _expand_indonesian_stems(tokens: Sequence[str]) -> list[str]:
    """Expand Indonesian tokens with lightweight morphological stems for recall.

    Handles common suffixes (-ku/-mu/-nya/-kan/-in) and circumfix ke-...-an
    (e.g., 'keraguanku' -> 'keraguan' -> 'ragu', 'ceritain' -> 'cerita').
    """
    expanded: list[str] = []
    seen: set[str] = set()

    def _push(t: str) -> None:
        if len(t) >= 3 and t not in _FTS_STOPWORDS and t not in seen:
            seen.add(t)
            expanded.append(t)

    for tok in tokens:
        _push(tok)
        stem = tok
        for suf in ("nya", "kan", "ku", "mu", "in"):
            if stem.endswith(suf) and len(stem) - len(suf) >= 4:
                stem = stem[: -len(suf)]
                _push(stem)
                break
        if stem.startswith("ke") and stem.endswith("an") and len(stem) >= 7:
            inner = stem[2:-2]
            _push(inner)
        if stem.startswith("per") and stem.endswith("an") and len(stem) >= 8:
            inner = stem[3:-2]
            _push(inner)
    return expanded


def _tokenize_fts(query: str) -> list[str]:
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall((query or "").lower()):
        if len(tok) >= 3 and tok not in _FTS_STOPWORDS and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return _expand_indonesian_stems(tokens)


@dataclass(frozen=True)
class PersonRecord:
    """A person mentioned by the user and their evolving relationship.

    Who they are (names, relationship) and ``facts`` about them live here. What happened
    with them is an ``EpisodeRecord`` that links to them.
    """

    person_id: str
    canonical_name: str
    aliases: tuple[str, ...]
    relationship_to_user: str
    relationship_status: str
    relationship_history: tuple[dict[str, Any], ...]
    facts: tuple[PersonFact, ...]
    disambiguator: Optional[str]
    first_mentioned_at: str
    last_mentioned_at: str
    confidence: float
    status: str
    merged_into_person_id: Optional[str]
    source_request_id: Optional[str]
    created_at: str
    updated_at: str
    preferred_reference: Optional[str] = None
    alias_provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    owner_id: str = ""

    def get_fact(self, fact_key: str) -> Optional[PersonFact]:
        """Return the active structured ``PersonFact`` matching ``fact_key``, if any."""
        wanted = (fact_key or "").strip().lower()
        for fact in self.facts:
            if fact.status == "active" and fact.fact_key.lower() == wanted:
                return fact
        return None

    @property
    def structured_facts(self) -> tuple[dict[str, Any], ...]:
        """Active facts with full entity ownership and provenance metadata."""
        return tuple(
            {
                "person_id": self.person_id,
                "owner_id": self.owner_id,
                "fact_key": fact.fact_key,
                "fact_value": fact.fact_value or fact.text,
                "text": fact.text,
                "topic": fact.topic,
                "source": fact.source.value,
                "source_request_id": fact.source_request_id,
                "told_at": fact.told_at,
                "confidence": fact.confidence,
                "status": fact.status,
                "history": [dict(h) for h in fact.history],
            }
            for fact in self.facts
        )

    @property
    def names(self) -> PersonNames:
        """A working copy of every name, with the kind and the source of each."""
        return PersonNames(
            self.canonical_name, list(self.aliases), self.preferred_reference, NameLedger(self.alias_provenance)
        )

    @property
    def relevant_context(self) -> tuple[str, ...]:
        """``facts`` without their sources."""
        return tuple(fact.text for fact in self.facts)

    @property
    def owner_given_nickname(self) -> Optional[str]:
        """What the user calls them, as opposed to a name that everybody uses."""
        return self.names.nickname

    @property
    def common_aliases(self) -> tuple[str, ...]:
        """``aliases`` without the user's own nickname for the person."""
        return tuple(self.names.common_aliases)

    @property
    def effective_reference(self) -> str:
        """Return user's preferred nickname if configured, else canonical_name."""
        pref = (self.preferred_reference or "").strip()
        return pref if pref else self.canonical_name

    @property
    def all_names(self) -> tuple[str, ...]:
        """Deduplicated tuple of canonical name, preferred reference, and all aliases."""
        names: list[str] = []
        seen: set[str] = set()
        for nm in (self.canonical_name, self.preferred_reference, *self.aliases):
            clean = (nm or "").strip()
            if clean and _norm_key(clean) not in seen:
                seen.add(_norm_key(clean))
                names.append(clean)
        return tuple(names)

    @property
    def display_label(self) -> str:
        rel = RELATIONSHIP_DISPLAY_ID.get(self.relationship_to_user, self.relationship_to_user)
        pref_part = (
            f" / {self.preferred_reference}"
            if self.preferred_reference
            and _norm_key(self.preferred_reference) != _norm_key(self.canonical_name)
            else ""
        )
        if self.disambiguator and self.disambiguator.strip().lower() not in rel.lower():
            return f"{self.canonical_name}{pref_part} ({rel} — {self.disambiguator})"
        return f"{self.canonical_name}{pref_part} ({rel})"


@dataclass(frozen=True)
class EpisodeRecord:
    """A structured episodic summary of an important user-shared story."""

    episode_id: str
    occurred_date: str
    topic: str
    summary: str
    user_stated_feelings: Optional[str]
    user_intent: Optional[str]
    unresolved_context: Optional[str]
    importance: str
    status: str
    people_ids: tuple[str, ...]
    people_names: tuple[str, ...]
    source_request_id: Optional[str]
    confidence: float
    created_at: str
    updated_at: str
    extraction_provenance: str = "automatic"
    requested_continuation: Optional[str] = None
    linked_thread_id: Optional[str] = None
    persistence_status: str = "committed"
    idempotency_key: Optional[str] = None
    resolution_state: str = "active"
    background_context: Optional[str] = None
    key_facts: tuple[str, ...] = ()
    chronology: tuple[dict[str, str], ...] = ()
    user_perspective: Optional[str] = None
    user_concerns: Optional[str] = None
    already_discussed: tuple[str, ...] = ()
    latest_development: Optional[str] = None
    uncertainty_notes: Optional[str] = None
    attribution: Optional[str] = None  # StatementAttribution as JSON; None before M5.6

    @property
    def told_text(self) -> str:
        """What the user told, sentence by sentence, without saying the same twice."""
        parts: list[str] = []
        for part in (self.background_context, self.summary, *self.key_facts, self.latest_development):
            part = (part or "").strip()
            if part and not any(part.rstrip(".") in kept for kept in parts):
                parts.append(part)
        return "\n".join(parts)


@dataclass(frozen=True)
class EpisodeRevision:
    """Versioned audit record of an episodic memory creation, development, or user edit."""

    revision_id: str
    episode_id: str
    version_number: int
    change_type: str
    previous_summary: Optional[str]
    new_summary: str
    previous_latest_development: Optional[str]
    new_latest_development: Optional[str]
    reason: Optional[str]
    source_request_id: Optional[str]
    created_at: str


@dataclass(frozen=True)
class ThreadRecord:
    """A persistent cross-session conversation thread."""

    thread_id: str
    topic: str
    title: str
    people_ids: tuple[str, ...]
    last_known_context: str
    already_explained: tuple[str, ...]
    status: str
    user_preference_mode: str
    sensitive_for_greeting: bool
    first_discussed_at: str
    last_discussed_at: str
    source_request_id: Optional[str]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class SensitiveRecordMeta:
    """Metadata-only view of an encrypted sensitive record (never contains plaintext)."""

    record_id: str
    record_type: str
    label: str
    encryption_scheme: str
    masked_preview: str
    explicit_user_request: bool
    source_request_id: Optional[str]
    status: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class EntityResolutionResult:
    """Outcome of resolving person references (names, aliases, relationships, pronouns)."""

    matched_people: tuple[PersonRecord, ...] = ()
    ambiguous: bool = False
    ambiguous_candidates: tuple[PersonRecord, ...] = ()
    resolution_method: str = "none"
    clarification_hint: Optional[str] = None
    matched_via_pronoun: bool = False

    @property
    def is_single_entity(self) -> bool:
        return len(self.matched_people) == 1 and not self.ambiguous


_SELECT_PERSON = (
    "SELECT * FROM memory_people WHERE profile_id = active_profile() AND person_id = ?"
)
_SELECT_EPISODE = (
    "SELECT * FROM memory_episodes WHERE profile_id = active_profile() AND episode_id = ?"
)
_SELECT_THREAD = (
    "SELECT * FROM memory_threads WHERE profile_id = active_profile() AND thread_id = ?"
)
_SELECT_SENSITIVE = (
    "SELECT * FROM memory_sensitive_records WHERE profile_id = active_profile() AND record_id = ?"
)


class LongitudinalMemoryStore:
    """Manages M5.2 longitudinal personal memory tables inside ``MemoryManager``'s DB."""

    def __init__(
        self,
        memory_manager: "MemoryManager",
        vault: Optional[LocalSensitiveVault] = None,
    ) -> None:
        self._mm = memory_manager
        self._vault = vault or LocalSensitiveVault()

    @property
    def policy(self) -> MemoryPolicy:
        return self._mm.policy

    @property
    def vault(self) -> LocalSensitiveVault:
        return self._vault

    # ------------------------------------------------------------------
    # 1. Structured Profile Identity & Communication Preferences
    # ------------------------------------------------------------------

    def get_preferred_addressing_name(self) -> Optional[str]:
        """Return ONLY the user's preferred/calling name — NEVER full legal name.

        The active profile record is authoritative; memories are a fallback for an
        owner whose profile has no calling name yet.
        """
        profile_name = self._mm.active_profile.preferred_name
        if profile_name:
            return profile_name
        items = self._mm.list_memories(
            category=MemoryCategory.PROFILE.value,
            status=MemoryStatus.ACTIVE.value,
            limit=40,
        )
        by_key = {item.memory_key.strip().lower(): item.memory_value.strip() for item in items}

        for key in ("profile.preferred_name", "profile.nickname"):
            val = by_key.get(key, "").strip()
            if val:
                return val

        # Backward compatibility with M4.2 single-word profile.name
        legacy_name = by_key.get("profile.name", "").strip()
        if legacy_name:
            # Never greet with a 3+ word full legal name if preferred_name wasn't given
            full_name = by_key.get("profile.full_name", "").strip()
            if full_name and legacy_name.lower() == full_name.lower() and len(legacy_name.split()) >= 2:
                return None
            if len(legacy_name.split()) >= 3:
                return None
            return legacy_name
        return None

    def get_full_name(self) -> Optional[str]:
        """Return stored full legal name when explicitly requested by user."""
        items = self._mm.list_memories(
            category=MemoryCategory.PROFILE.value,
            status=MemoryStatus.ACTIVE.value,
            limit=40,
        )
        by_key = {item.memory_key.strip().lower(): item.memory_value.strip() for item in items}
        full_name = by_key.get("profile.full_name", "").strip()
        if full_name:
            return full_name
        legacy_name = by_key.get("profile.name", "").strip()
        if legacy_name and len(legacy_name.split()) >= 2:
            return legacy_name
        return None

    def set_preferred_name(
        self,
        preferred_name: str,
        *,
        source_request_id: Optional[str] = None,
        confidence: float = 0.96,
        source_utterance: Optional[str] = None,
        allow_user_manual_edit: bool = False,
    ) -> Any:
        """Persist preferred addressing name immediately (superseding old value)."""
        from continual_learning.memory.memory_manager import MemoryCandidate

        cleaned = _clean_text(preferred_name, max_len=60)
        cand = MemoryCandidate(
            category=MemoryCategory.PROFILE.value,
            memory_key="profile.preferred_name",
            memory_value=cleaned,
            confidence=confidence,
            importance=0.95,
            source_request_id=source_request_id,
            extraction_method="user_manual" if allow_user_manual_edit else "rule_structured",
            source_utterance=source_utterance,
        )
        outcome = self._mm.save_candidate(cand, allow_user_manual_edit=allow_user_manual_edit)
        # Keep legacy profile.name synchronized only when it isn't holding a multi-word legal name
        if outcome.action in ("saved", "updated", "duplicate"):
            existing_items = self._mm.list_memories(
                category=MemoryCategory.PROFILE.value,
                status=MemoryStatus.ACTIVE.value,
                limit=40,
            )
            by_key = {i.memory_key.strip().lower(): i.memory_value.strip() for i in existing_items}
            legacy = by_key.get("profile.name", "")
            if not legacy or len(legacy.split()) <= 2:
                self._mm.save_candidate(
                    MemoryCandidate(
                        category=MemoryCategory.PROFILE.value,
                        memory_key="profile.name",
                        memory_value=cleaned,
                        confidence=confidence,
                        importance=0.90,
                        source_request_id=source_request_id,
                        extraction_method="user_manual" if allow_user_manual_edit else "rule_structured",
                        source_utterance=source_utterance,
                    ),
                    allow_user_manual_edit=allow_user_manual_edit,
                )
        return outcome

    def set_full_name(
        self,
        full_name: str,
        *,
        source_request_id: Optional[str] = None,
        confidence: float = 0.96,
        source_utterance: Optional[str] = None,
        allow_user_manual_edit: bool = False,
    ) -> Any:
        """Persist user's full name separately from preferred addressing name."""
        from continual_learning.memory.memory_manager import MemoryCandidate

        cleaned = _clean_text(full_name, max_len=120)
        return self._mm.save_candidate(
            MemoryCandidate(
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.full_name",
                memory_value=cleaned,
                confidence=confidence,
                importance=0.88,
                source_request_id=source_request_id,
                extraction_method="user_manual" if allow_user_manual_edit else "rule_structured",
                source_utterance=source_utterance,
            ),
            allow_user_manual_edit=allow_user_manual_edit,
        )

    def get_pronoun_style(self) -> str:
        """Return user's explicit pronoun/register preference or ``auto_mirror``."""
        items = self._mm.list_memories(
            category=MemoryCategory.PREFERENCE.value,
            status=MemoryStatus.ACTIVE.value,
            limit=40,
        )
        for item in items:
            if item.memory_key.strip().lower() == "preference.pronoun_style":
                val = item.memory_value.strip()
                if val in VALID_PRONOUN_STYLES:
                    return val
                low = val.lower()
                if "gue" in low or "lo" in low or "lu" in low:
                    return "gue-lo"
                if "saya" in low or "anda" in low or "formal" in low:
                    return "saya-Anda"
                if "aku" in low or "kamu" in low:
                    return "aku-kamu"
                if "nama" in low or "name" in low:
                    return "name_based"
                if "netral" in low or "neutral" in low:
                    return "neutral"
        return "auto_mirror"

    def get_communication_preferences(self) -> dict[str, str]:
        """Return active communication & topic preferences as a clean dict."""
        items = self._mm.list_memories(
            category=MemoryCategory.PREFERENCE.value,
            status=MemoryStatus.ACTIVE.value,
            limit=50,
        )
        prefs: dict[str, str] = {}
        for item in items:
            prefs[item.memory_key.strip().lower()] = item.memory_value.strip()
        return prefs

    # ------------------------------------------------------------------
    # Internal FTS5 sync helpers
    # ------------------------------------------------------------------

    def _sync_fts(
        self,
        conn: sqlite3.Connection,
        *,
        entity_id: str,
        entity_type: str,
        title: str,
        body: str,
        is_searchable: bool,
    ) -> None:
        if not self._mm.fts5_available:
            return
        try:
            conn.execute(
                "DELETE FROM memory_longitudinal_fts WHERE entity_id = ? AND entity_type = ?",
                (entity_id, entity_type),
            )
            if is_searchable:
                conn.execute(
                    """
                    INSERT INTO memory_longitudinal_fts (entity_id, entity_type, title, body)
                    VALUES (?, ?, ?, ?)
                    """,
                    (entity_id, entity_type, title, body),
                )
        except sqlite3.Error as exc:
            logger.debug("Longitudinal FTS5 sync skipped (%s).", exc)

    # ------------------------------------------------------------------
    # 2. People & Relationship Memory
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_person(row: sqlite3.Row) -> PersonRecord:
        keys = set(row.keys()) if hasattr(row, "keys") else set()
        aliases = tuple(str(x) for x in _safe_json_list(row["aliases_json"]) if str(x).strip())
        history = tuple(
            x for x in _safe_json_list(row["relationship_history_json"]) if isinstance(x, dict)
        )
        pref_ref = (
            str(row["preferred_reference"]).strip()
            if "preferred_reference" in keys and row["preferred_reference"]
            else None
        )
        alias_prov = (
            _safe_json_dict(row["alias_provenance_json"])
            if "alias_provenance_json" in keys
            else {}
        )
        # aliases_json holds what others call the person; the user's nickname has its own column
        if pref_ref and _norm_key(pref_ref) not in {_norm_key(n) for n in (row["canonical_name"], *aliases)}:
            aliases = (*aliases, pref_ref)
        return PersonRecord(
            person_id=str(row["person_id"]),
            canonical_name=str(row["canonical_name"]),
            aliases=aliases,
            relationship_to_user=str(row["relationship_to_user"]),
            relationship_status=str(row["relationship_status"]),
            relationship_history=history,
            facts=tuple(PersonFacts(_safe_json_list(row["relevant_context_json"]))),
            disambiguator=row["disambiguator"],
            first_mentioned_at=str(row["first_mentioned_at"]),
            last_mentioned_at=str(row["last_mentioned_at"]),
            confidence=float(row["confidence"]),
            status=str(row["status"]),
            merged_into_person_id=row["merged_into_person_id"],
            source_request_id=row["source_request_id"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            preferred_reference=pref_ref,
            alias_provenance=alias_prov,
            owner_id=str(row["profile_id"]) if "profile_id" in keys and row["profile_id"] else "",
        )

    def may_keep_fact(self, text: str) -> bool:
        return self._clean_fact(text) is not None

    def _clean_fact(self, note: Optional[str]) -> Optional[str]:
        """What may be kept about somebody else, or None for contact and other sensitive data."""
        cleaned = _clean_text(note, max_len=200)
        if not cleaned:
            return None
        if self.policy.contains_sensitive_or_prohibited_content(cleaned) is not None:
            return None
        if _THIRD_PARTY_PII_RE.search(cleaned):
            return None
        return cleaned

    def _index_person_row(self, conn: sqlite3.Connection, person: PersonRecord) -> None:
        title = " ".join(
            part
            for part in (
                person.canonical_name,
                person.preferred_reference or "",
                " ".join(person.aliases),
                person.disambiguator or "",
            )
            if part
        )
        body = " ".join(
            part
            for part in (
                person.relationship_to_user,
                RELATIONSHIP_DISPLAY_ID.get(person.relationship_to_user, ""),
                person.relationship_status,
                # A fact is found through its person: "aku mau kopi" must not bring up who likes it
                " ".join(fact.text for fact in person.facts if not fact.topic),
            )
            if part
        )
        self._sync_fts(
            conn,
            entity_id=person.person_id,
            entity_type="person",
            title=title,
            body=body,
            is_searchable=(person.status == "active"),
        )

    def _source_of(self, label: Optional[str]) -> InfoSource:
        """``label`` as a source, where only an owner who used the device speaks as the owner."""
        source = info_source(label)
        if source is InfoSource.OWNER_STATEMENT and not (
            self._mm.active_profile.is_owner and self._mm.active_speaker.permissions.administer
        ):
            return InfoSource.SPEAKER_STATEMENT
        return source

    def _clean_name(self, name: Optional[str], *, max_len: int = 60) -> Optional[str]:
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        cleaned = _clean_text(name, max_len=max_len) or None
        if cleaned:
            violation = self.policy.contains_sensitive_or_prohibited_content(cleaned)
            if violation is not None:
                raise MemoryPolicyRejectedError(violation[0], violation[1])
        return cleaned

    def _clean_stated(self, names: StatedNames) -> StatedNames:
        def several(given: Sequence[str]) -> tuple[str, ...]:
            return tuple(n for n in (self._clean_name(g) for g in given) if n and len(n) >= 2)

        return StatedNames(
            full=self._clean_name(names.full, max_len=80),
            common=several(names.common),
            nicknames=several(names.nicknames),
            extra_nicknames=several(names.extra_nicknames),
            chosen=self._clean_name(names.chosen),
        )

    @staticmethod
    def _name_columns(names: PersonNames) -> tuple[str, str, Optional[str], str]:
        """Values of canonical_name, aliases_json, preferred_reference, alias_provenance_json."""
        names.tidy()
        return (
            names.canonical,
            json.dumps(names.common_aliases, ensure_ascii=False),
            names.preferred,
            names.ledger.to_json(),
        )

    def upsert_person(
        self,
        *,
        canonical_name: str,
        relationship_to_user: str = "acquaintance",
        aliases: Sequence[str] = (),
        preferred_reference: Optional[str] = None,
        names: StatedNames = StatedNames(),
        alias_source: str = "explicit_user_statement",
        relationship_status: str = "active",
        context_note: Optional[str] = None,
        disambiguator: Optional[str] = None,
        source_request_id: Optional[str] = None,
        confidence: float = 0.85,
        separate_from: Sequence[str] = (),
        introduces: bool = False,
        now_utc: Optional[datetime] = None,
    ) -> tuple[PersonRecord, str]:
        """Create a person, or add what is new to the one already known. Nothing gets lost.

        ``names`` are the further names a message gives. ``aliases`` and
        ``preferred_reference`` do the same for callers that do not tell kinds of names
        apart. ``separate_from`` lists people known to be somebody else, whatever their name
        is. With ``introduces`` the relationship only says who is meant ("temanku Cinta"), so
        it never ends a closer one: the partner of the same name is then another person.

        Returns ``(person_record, action)`` where ``action`` is ``'saved'``,
        ``'updated'``, or ``'transitioned'``.
        """
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        self._mm.require_persistence()
        clean_name = self._clean_name(canonical_name, max_len=80)
        if not clean_name or len(clean_name) < 2:
            raise MemoryPolicyRejectedError("invalid_person_name", "Nama orang terlalu pendek.")

        rel = (relationship_to_user or "acquaintance").strip().lower()
        if rel not in VALID_RELATIONSHIPS:
            rel = "other"

        rel_status = _clean_text(relationship_status or ("ended" if rel == "ex_partner" else "active"), 40).lower()
        clean_disamb = _clean_text(disambiguator, max_len=80) or None
        clean_note = self._clean_fact(context_note)
        source = self._source_of(alias_source)
        theirs = source is InfoSource.SELF_INTRODUCTION
        stated = self._clean_stated(
            StatedNames(
                full=names.full,
                common=(*names.common, *(a for a in aliases if _norm_key(a) != _norm_key(preferred_reference))),
                nicknames=(*((preferred_reference,) if preferred_reference and not theirs else ()), *names.nicknames),
                extra_nicknames=names.extra_nicknames,
                chosen=names.chosen or (preferred_reference if theirs else None),
            )
        )

        now_iso = _utc_now_iso(now_utc)
        said = {"source_request_id": source_request_id, "at": now_iso}
        norm_names = {_norm_key(n) for n in (clean_name, *stated)}
        conf = round(max(0.0, min(1.0, float(confidence))), 4)

        with self._mm._transaction() as conn:
            active_rows = conn.execute(
                "SELECT * FROM memory_people "
                "WHERE profile_id = active_profile() AND status = 'active' ORDER BY last_mentioned_at DESC"
            ).fetchall()
            active_people = [
                p for p in map(self._row_to_person, active_rows) if p.person_id not in separate_from
            ]

            matched: Optional[PersonRecord] = None
            for existing in active_people:
                if not norm_names & {_norm_key(n) for n in existing.all_names}:
                    continue
                if introduces and existing.relationship_to_user == "partner" and rel in (
                    "best_friend", "friend", "classmate", "colleague",
                ):
                    continue

                # Check disambiguators to prevent merging two distinct people with the same name
                if clean_disamb and existing.disambiguator:
                    if _norm_key(clean_disamb) != _norm_key(existing.disambiguator):
                        continue
                elif (
                    clean_disamb
                    and not existing.disambiguator
                    and existing.relationship_to_user != rel
                    and (existing.relationship_to_user, rel) not in _COMPATIBLE_TRANSITIONS
                ):
                    # Distinct role + explicit disambiguator -> separate person!
                    continue
                elif (
                    existing.disambiguator
                    and not clean_disamb
                    and existing.relationship_to_user != rel
                    and rel not in ("acquaintance", "other")
                    and (existing.relationship_to_user, rel) not in _COMPATIBLE_TRANSITIONS
                ):
                    continue
                elif (
                    existing.relationship_to_user != rel
                    and rel not in ("acquaintance", "other")
                    and existing.relationship_to_user not in ("acquaintance", "other")
                    and (existing.relationship_to_user, rel) not in _COMPATIBLE_TRANSITIONS
                ):
                    # e.g., Rina (classmate) vs Rina (colleague) — incompatible non-transitional roles
                    continue

                matched = existing
                break

            if matched is None and rel in _ONE_OF_A_KIND:
                # "Cinta adalah pacarku" about the partner stored as Cinta Dina Puspita
                same = [
                    p for p in active_people
                    if p.relationship_to_user == rel
                    and (
                        is_part_of_name(clean_name, p.canonical_name)
                        or is_part_of_name(p.canonical_name, clean_name)
                    )
                ]
                matched = same[0] if len(same) == 1 else None

            if matched is None:
                person_id = str(uuid.uuid4())
                facts = PersonFacts()
                if clean_note:
                    facts.tell(clean_note, topic_of(clean_note), source, **said)
                person_names = PersonNames(clean_name, [], None, NameLedger())
                person_names.ledger.record(clean_name, NameKind.INTRODUCED, source, **said)
                person_names.state(stated, source, **said)
                canonical, aliases_json, preferred, provenance = self._name_columns(person_names)
                conn.execute(
                    """
                    INSERT INTO memory_people (
                        profile_id, person_id, canonical_name, aliases_json, relationship_to_user,
                        relationship_status, relationship_history_json, relevant_context_json,
                        disambiguator, first_mentioned_at, last_mentioned_at, confidence,
                        status, merged_into_person_id, source_request_id, created_at, updated_at,
                        preferred_reference, alias_provenance_json
                    )
                    VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        person_id,
                        canonical,
                        aliases_json,
                        rel,
                        rel_status,
                        json.dumps([], ensure_ascii=False),
                        facts.to_json(),
                        clean_disamb,
                        now_iso,
                        now_iso,
                        conf,
                        source_request_id,
                        now_iso,
                        now_iso,
                        preferred,
                        provenance,
                    ),
                )
                row = conn.execute(
                    _SELECT_PERSON, (person_id,)
                ).fetchone()
                person = self._row_to_person(row)
                self._index_person_row(conn, person)
                self._note_relationship(conn, person, previous=None, now_iso=now_iso)
                return person, "saved"

            # Update existing matched person cleanly
            person_names = matched.names
            person_names.introduce(clean_name, source, **said)
            person_names.state(stated, source, **said)
            canonical, aliases_json, preferred, provenance = self._name_columns(person_names)

            facts = PersonFacts(matched.facts)
            if clean_note:
                facts.tell(clean_note, topic_of(clean_note), source, **said)

            history_list = list(matched.relationship_history)
            new_rel = matched.relationship_to_user
            new_rel_status = matched.relationship_status
            action = "updated"
            specified = rel not in UNSPECIFIED_RELATIONSHIPS
            if introduces and matched.relationship_to_user == "best_friend" and rel in (
                "friend", "classmate", "colleague",
            ):
                rel, specified = matched.relationship_to_user, False  # "temanku" is also true of a best friend

            if rel != matched.relationship_to_user and specified:
                prev_records = open_owner_relationship_snapshot(conn, matched.person_id)
                history_list.append(
                    {
                        "from_relationship": matched.relationship_to_user,
                        "to_relationship": rel,
                        "from_status": matched.relationship_status,
                        "to_status": rel_status,
                        "changed_at": now_iso,
                        "note": clean_note or "",
                        "source_request_id": source_request_id,
                        "prev_records": prev_records,
                    }
                )
                new_rel = rel
                new_rel_status = rel_status
                action = "transitioned"
            elif specified and rel_status:
                new_rel_status = rel_status

            new_disamb = matched.disambiguator or clean_disamb
            new_conf = max(matched.confidence, conf)

            conn.execute(
                """
                UPDATE memory_people
                SET canonical_name = ?,
                    aliases_json = ?,
                    preferred_reference = ?,
                    alias_provenance_json = ?,
                    relationship_to_user = ?,
                    relationship_status = ?,
                    relationship_history_json = ?,
                    relevant_context_json = ?,
                    disambiguator = ?,
                    last_mentioned_at = ?,
                    confidence = ?,
                    source_request_id = COALESCE(source_request_id, ?),
                    updated_at = ?
                WHERE profile_id = active_profile() AND person_id = ?
                """,
                (
                    canonical,
                    aliases_json,
                    preferred,
                    provenance,
                    new_rel,
                    new_rel_status,
                    json.dumps(history_list, ensure_ascii=False),
                    facts.to_json(),
                    new_disamb,
                    now_iso,
                    new_conf,
                    source_request_id,
                    now_iso,
                    matched.person_id,
                ),
            )
            row = conn.execute(
                _SELECT_PERSON, (matched.person_id,)
            ).fetchone()
            person = self._row_to_person(row)
            self._index_person_row(conn, person)
            if specified:
                self._note_relationship(
                    conn, person, previous=matched.relationship_to_user, now_iso=now_iso
                )
            return person, action

    def name_person(
        self,
        person_id: str,
        names: StatedNames,
        *,
        source: str = "explicit_user_statement",
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> PersonRecord:
        """Add what was said about somebody's names. Saying it again changes nothing."""
        self._mm.require_persistence()
        stated = self._clean_stated(names)
        now_iso = _utc_now_iso(now_utc)
        with self._mm._transaction() as conn:
            row = conn.execute(_SELECT_PERSON, (person_id,)).fetchone()
            if row is None:
                raise KeyError(f"Person {person_id!r} not found.")
            person = self._row_to_person(row)
            before = self._name_columns(person.names)
            person_names = person.names
            person_names.state(
                stated, self._source_of(source), source_request_id=source_request_id, at=now_iso
            )
            after = self._name_columns(person_names)
            if after == before:
                return person
            return self._write_names(conn, person_id, after, now_iso)

    def _write_names(
        self, conn: sqlite3.Connection, person_id: str, columns: tuple[str, str, Optional[str], str], now_iso: str
    ) -> PersonRecord:
        conn.execute(
            """
            UPDATE memory_people
            SET canonical_name = ?, aliases_json = ?, preferred_reference = ?,
                alias_provenance_json = ?, updated_at = ?
            WHERE profile_id = active_profile() AND person_id = ?
            """,
            (*columns, now_iso, person_id),
        )
        person = self._row_to_person(conn.execute(_SELECT_PERSON, (person_id,)).fetchone())
        self._index_person_row(conn, person)
        return person

    def note_facts(
        self,
        person_id: str,
        told: Sequence[FactStatement],
        *,
        source: str = "explicit_user_statement",
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> bool:
        """Keep what was said about somebody. Saying it again changes nothing."""
        self._mm.require_persistence()
        now_iso = _utc_now_iso(now_utc)
        src = self._source_of(source)
        with self._mm._transaction() as conn:
            row = conn.execute(_SELECT_PERSON, (person_id,)).fetchone()
            if row is None:
                raise KeyError(f"Person {person_id!r} not found.")
            facts = PersonFacts(self._row_to_person(row).facts)
            changed = [
                facts.tell(
                    fact.text,
                    fact.topic,
                    src,
                    source_request_id=source_request_id,
                    at=now_iso,
                    fact_key=fact.fact_key,
                    fact_value=fact.fact_value,
                    confidence=0.90 if src.is_owner else 0.85,
                )
                for fact in told
                if self._clean_fact(fact.text) == fact.text
            ]
            if any(changed):
                self._write_facts(conn, person_id, facts, now_iso)
                updated = self._row_to_person(conn.execute(_SELECT_PERSON, (person_id,)).fetchone())
                self._index_person_row(conn, updated)
                return True
            return False

    def note_reconciled_fact(
        self,
        person_id: str,
        *,
        text: str,
        topic: str,
        fact_key: str,
        fact_value: str,
        source: InfoSource,
        source_request_id: Optional[str] = None,
        told_at: Optional[str] = None,
        confidence: float = 0.90,
        reconciled_from: Optional[dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
    ) -> str:
        """Persist a single reconciled structured PersonFact inside an isolated SAVEPOINT.

        Returns ``"created"``, ``"updated"``, or ``"duplicate"``.
        """
        self._mm.require_persistence()
        cleaned = self._clean_fact(text)
        if cleaned is None:
            raise ValueError("Fakta tidak lolos filter kebijakan keamanan.")
        now_iso = _utc_now_iso(now_utc)
        eff_told_at = told_at or now_iso
        with self._mm._transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            sp = "sp_reconcile_person_fact"
            conn.execute(f"SAVEPOINT {sp}")
            try:
                row = conn.execute(_SELECT_PERSON, (person_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Person {person_id!r} not found.")
                existing_person = self._row_to_person(row)
                had_key = existing_person.get_fact(fact_key) is not None if fact_key else False
                facts = PersonFacts(existing_person.facts)
                wrote = facts.tell(
                    cleaned,
                    topic,
                    source,
                    source_request_id=source_request_id,
                    at=eff_told_at,
                    fact_key=fact_key,
                    fact_value=fact_value,
                    confidence=confidence,
                    reconciled_from=reconciled_from,
                )
                if not wrote:
                    conn.execute(f"RELEASE SAVEPOINT {sp}")
                    return "duplicate"
                self._write_facts(conn, person_id, facts, now_iso)
                updated = self._row_to_person(conn.execute(_SELECT_PERSON, (person_id,)).fetchone())
                self._index_person_row(conn, updated)
                conn.execute(f"RELEASE SAVEPOINT {sp}")
                return "updated" if had_key else "created"
            except Exception:
                try:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                    conn.execute(f"RELEASE SAVEPOINT {sp}")
                except sqlite3.Error:
                    pass
                raise

    def normalize_person_facts(
        self,
        person_id: str,
        *,
        now_utc: Optional[datetime] = None,
    ) -> bool:
        """Upgrade legacy PersonFact JSON entries in-place so canonical keys/values are persisted."""
        self._mm.require_persistence()
        now_iso = _utc_now_iso(now_utc)
        with self._mm._transaction() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(_SELECT_PERSON, (person_id,)).fetchone()
            if row is None:
                return False
            raw_json = str(row["relevant_context_json"] or "[]")
            person = self._row_to_person(row)
            normalized_json = PersonFacts(person.facts).to_json()
            if normalized_json == raw_json:
                return False
            self._write_facts(conn, person_id, PersonFacts(person.facts), now_iso)
            updated = self._row_to_person(conn.execute(_SELECT_PERSON, (person_id,)).fetchone())
            self._index_person_row(conn, updated)
            return True

    @staticmethod
    def _write_facts(conn: sqlite3.Connection, person_id: str, facts: PersonFacts, now_iso: str) -> None:
        conn.execute(
            "UPDATE memory_people SET relevant_context_json = ?, updated_at = ? "
            "WHERE profile_id = active_profile() AND person_id = ?",
            (facts.to_json(), now_iso, person_id),
        )

    def take_back_about_people(self, request_id: str) -> int:
        """Undo names, facts, and relationship changes one message made on existing people."""
        changed = 0
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_people WHERE profile_id = active_profile() "
                "AND status = 'active' AND ("
                "alias_provenance_json LIKE ? OR relevant_context_json LIKE ? "
                "OR relationship_history_json LIKE ?)",
                (f"%{request_id}%", f"%{request_id}%", f"%{request_id}%"),
            ).fetchall()
            for person in map(self._row_to_person, rows):
                names, facts = person.names, PersonFacts(person.facts)
                took_names = names.take_back(request_id)
                if took_names:
                    self._write_names(conn, person.person_id, self._name_columns(names), now_iso)
                took_facts = facts.take_back(request_id)
                if took_facts:
                    self._write_facts(conn, person.person_id, facts, now_iso)
                took_rel = False
                history_list = list(person.relationship_history)
                popped: list[dict[str, Any]] = []
                while history_list and history_list[-1].get("source_request_id") == request_id:
                    popped.append(history_list.pop())
                if popped:
                    took_rel = True
                    earliest = popped[-1]
                    restored_rel = str(earliest.get("from_relationship") or person.relationship_to_user)
                    restored_status = str(earliest.get("from_status") or "active")
                    conn.execute(
                        """
                        UPDATE memory_people
                        SET relationship_to_user = ?,
                            relationship_status = ?,
                            relationship_history_json = ?,
                            updated_at = ?
                        WHERE profile_id = active_profile() AND person_id = ?
                        """,
                        (
                            restored_rel,
                            restored_status,
                            json.dumps(history_list, ensure_ascii=False),
                            now_iso,
                            person.person_id,
                        ),
                    )
                    for entry in popped:
                        changed_at = str(entry.get("changed_at") or "")
                        prev_records = entry.get("prev_records")
                        if changed_at:
                            undo_owner_relationship(
                                conn,
                                contact_id=person.person_id,
                                changed_at=changed_at,
                                prev_records=prev_records if isinstance(prev_records, list) else [],
                                now=now_iso,
                            )
                    updated_p = self._row_to_person(
                        conn.execute(_SELECT_PERSON, (person.person_id,)).fetchone()
                    )
                    self._index_person_row(conn, updated_p)
                changed += bool(took_names or took_facts or took_rel)
        return changed

    def _note_relationship(
        self, conn: sqlite3.Connection, person: PersonRecord, *, previous: Optional[str], now_iso: str
    ) -> None:
        """Record whose word the current relationship is, and close the one before it."""
        note_owner_relationship(
            conn,
            contact_id=person.person_id,
            previous=previous,
            known_since=person.first_mentioned_at,
            current=person.relationship_to_user,
            now=now_iso,
            used_device=self._mm.active_speaker.permissions.administer,
        )

    def get_person(self, person_id: str) -> Optional[PersonRecord]:
        with self._mm._transaction() as conn:
            row = conn.execute(
                _SELECT_PERSON, (person_id,)
            ).fetchone()
            return self._row_to_person(row) if row is not None else None

    def list_people(
        self,
        *,
        status: str = "active",
        search_query: Optional[str] = None,
        limit: int = 200,
    ) -> list[PersonRecord]:
        clauses: list[str] = ["profile_id = active_profile()"]
        params: list[Any] = []
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if search_query and search_query.strip():
            like = f"%{search_query.strip().lower()}%"
            clauses.append(
                "(LOWER(canonical_name) LIKE ? OR LOWER(aliases_json) LIKE ? "
                "OR LOWER(COALESCE(preferred_reference, '')) LIKE ? "
                "OR LOWER(relationship_to_user) LIKE ? OR LOWER(COALESCE(disambiguator, '')) LIKE ?)"
            )
            params.extend([like] * 5)
        params.append(max(1, int(limit)))
        with self._mm._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM memory_people
                WHERE {' AND '.join(clauses)}
                ORDER BY last_mentioned_at DESC, updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._row_to_person(r) for r in rows]

    def update_person(
        self,
        person_id: str,
        *,
        canonical_name: Optional[str] = None,
        aliases: Optional[Sequence[str]] = None,
        preferred_reference: Optional[str] = None,
        clear_preferred_reference: bool = False,
        alias_source: str = "user_manual_edit",
        relationship_to_user: Optional[str] = None,
        relationship_status: Optional[str] = None,
        disambiguator: Optional[str] = None,
        facts: Optional[Sequence[str]] = None,
        source_request_id: Optional[str] = None,
        note: str = "user_manual_edit",
    ) -> PersonRecord:
        """Change a person directly, as the memory window does. ``None`` leaves a value as it is.

        ``facts`` is the complete list; facts that stay in it keep their source.
        """
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            row = conn.execute(
                _SELECT_PERSON, (person_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Person {person_id!r} not found.")
            existing = self._row_to_person(row)

            names = existing.names
            if clear_preferred_reference or any(
                given is not None for given in (canonical_name, aliases, preferred_reference)
            ):
                new_name = self._clean_name(canonical_name, max_len=80) if canonical_name is not None else None
                if canonical_name is not None and (not new_name or len(new_name) < 2):
                    raise MemoryPolicyRejectedError("invalid_person_name", "Nama orang terlalu pendek.")
                new_preferred = self._clean_name(preferred_reference)
                names.edit(
                    self._source_of(alias_source),
                    canonical=new_name,
                    others=None if aliases is None else [n for n in map(self._clean_name, aliases) if n],
                    preferred=new_preferred,
                    clear_preferred=clear_preferred_reference
                    or (preferred_reference is not None and new_preferred is None),
                    source_request_id=source_request_id,
                    at=now_iso,
                )
            new_name, aliases_json, new_pref_ref, provenance = self._name_columns(names)

            new_rel = existing.relationship_to_user
            new_rel_status = existing.relationship_status
            history_list = list(existing.relationship_history)
            if relationship_to_user is not None:
                candidate_rel = relationship_to_user.strip().lower()
                if candidate_rel not in VALID_RELATIONSHIPS:
                    candidate_rel = "other"
                if candidate_rel != existing.relationship_to_user:
                    target_status = (
                        relationship_status.strip().lower()
                        if relationship_status
                        else ("ended" if candidate_rel == "ex_partner" else "active")
                    )
                    prev_records = open_owner_relationship_snapshot(conn, person_id)
                    history_list.append(
                        {
                            "from_relationship": existing.relationship_to_user,
                            "to_relationship": candidate_rel,
                            "from_status": existing.relationship_status,
                            "to_status": target_status,
                            "changed_at": now_iso,
                            "note": note,
                            "source_request_id": source_request_id,
                            "prev_records": prev_records,
                        }
                    )
                    new_rel = candidate_rel
                    new_rel_status = target_status
            elif relationship_status is not None:
                new_rel_status = _clean_text(relationship_status, 40).lower() or existing.relationship_status

            new_disamb = existing.disambiguator
            if disambiguator is not None:
                new_disamb = _clean_text(disambiguator, max_len=80) or None

            known_facts = PersonFacts(existing.facts)
            if facts is not None:
                cleaned = [fact for fact in map(self._clean_fact, facts) if fact]
                known_facts.edit(cleaned, self._source_of(alias_source), at=now_iso)

            conn.execute(
                """
                UPDATE memory_people
                SET canonical_name = ?,
                    aliases_json = ?,
                    preferred_reference = ?,
                    alias_provenance_json = ?,
                    relationship_to_user = ?,
                    relationship_status = ?,
                    relationship_history_json = ?,
                    relevant_context_json = ?,
                    disambiguator = ?,
                    updated_at = ?
                WHERE profile_id = active_profile() AND person_id = ?
                """,
                (
                    new_name,
                    aliases_json,
                    new_pref_ref,
                    provenance,
                    new_rel,
                    new_rel_status,
                    json.dumps(history_list, ensure_ascii=False),
                    known_facts.to_json(),
                    new_disamb,
                    now_iso,
                    person_id,
                ),
            )
            updated = self._row_to_person(
                conn.execute(_SELECT_PERSON, (person_id,)).fetchone()
            )
            self._index_person_row(conn, updated)
            if relationship_to_user is not None:
                self._note_relationship(
                    conn, updated, previous=existing.relationship_to_user, now_iso=now_iso
                )
            return updated

    def add_person_alias(
        self,
        person_id: str,
        alias: str,
        *,
        set_as_preferred: bool = False,
        source: str = "explicit_user_alias",
        source_request_id: Optional[str] = None,
    ) -> PersonRecord:
        """Attach an alias with provenance to a canonical person record."""
        existing = self.get_person(person_id)
        if existing is None:
            raise KeyError(f"Person {person_id!r} not found.")
        clean_alias = _clean_text(alias, max_len=60)
        if not clean_alias:
            return existing
        return self.update_person(
            person_id,
            aliases=None if set_as_preferred else [*existing.aliases, clean_alias],
            preferred_reference=clean_alias if set_as_preferred else None,
            alias_source=source,
            source_request_id=source_request_id,
            note=f"add_alias:{source}",
        )

    def replace_person_alias(
        self,
        person_id: str,
        wrong_alias: str,
        right_alias: str,
        *,
        source: str = "explicit_user_alias_correction",
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> PersonRecord:
        """Atomically replace an alias/nickname so a failed turn can restore the previous one."""
        self._mm.require_persistence()
        clean_wrong = self._clean_name(wrong_alias)
        clean_right = self._clean_name(right_alias)
        if not clean_right:
            raise ValueError("Alias baru tidak boleh kosong.")
        now_iso = _utc_now_iso(now_utc)
        with self._mm._transaction() as conn:
            row = conn.execute(_SELECT_PERSON, (person_id,)).fetchone()
            if row is None:
                raise KeyError(f"Person {person_id!r} not found.")
            person = self._row_to_person(row)
            names = person.names
            names.replace_alias(
                clean_wrong or wrong_alias,
                clean_right,
                self._source_of(source),
                source_request_id=source_request_id,
                at=now_iso,
            )
            return self._write_names(conn, person_id, self._name_columns(names), now_iso)

    def remove_person_alias(self, person_id: str, alias: str) -> PersonRecord:
        """Remove an incorrectly linked alias (and clear preferred_reference if it matched)."""
        existing = self.get_person(person_id)
        if existing is None:
            raise KeyError(f"Person {person_id!r} not found.")
        target_norm = _norm_key(alias)
        remaining = [a for a in existing.aliases if _norm_key(a) != target_norm]
        clear_pref = bool(
            existing.preferred_reference and _norm_key(existing.preferred_reference) == target_norm
        )
        return self.update_person(
            person_id,
            aliases=remaining,
            clear_preferred_reference=clear_pref,
            note="remove_alias",
        )

    def set_preferred_reference(
        self,
        person_id: str,
        preferred_reference: Optional[str],
        *,
        source: str = "explicit_user_preference",
        source_request_id: Optional[str] = None,
    ) -> PersonRecord:
        """Set or clear the user's preferred way to refer to this person."""
        clean_pref = _clean_text(preferred_reference, max_len=60) or None
        return self.update_person(
            person_id,
            preferred_reference=clean_pref,
            clear_preferred_reference=(clean_pref is None),
            alias_source=source,
            source_request_id=source_request_id,
            note="set_preferred_reference",
        )

    def merge_people(self, primary_id: str, duplicate_id: str) -> PersonRecord:
        """Merge a duplicate person record cleanly into ``primary_id``."""
        if primary_id == duplicate_id:
            p = self.get_person(primary_id)
            if p is None:
                raise KeyError(f"Person {primary_id!r} not found.")
            return p

        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            p_row = conn.execute(_SELECT_PERSON, (primary_id,)).fetchone()
            d_row = conn.execute(_SELECT_PERSON, (duplicate_id,)).fetchone()
            if p_row is None or d_row is None:
                raise KeyError("Primary or duplicate person record not found.")

            primary = self._row_to_person(p_row)
            duplicate = self._row_to_person(d_row)

            names = primary.names
            added_aliases = names.absorb(duplicate.names)
            _, aliases_json, new_pref_ref, provenance = self._name_columns(names)

            facts = PersonFacts(primary.facts)
            added_facts = facts.absorb(duplicate.facts)
            merged_hist = list(primary.relationship_history) + list(duplicate.relationship_history)
            first_seen = min(primary.first_mentioned_at, duplicate.first_mentioned_at)
            last_seen = max(primary.last_mentioned_at, duplicate.last_mentioned_at)
            disamb = primary.disambiguator or duplicate.disambiguator

            conn.execute(
                """
                UPDATE memory_people
                SET aliases_json = ?,
                    preferred_reference = ?,
                    alias_provenance_json = ?,
                    relevant_context_json = ?,
                    relationship_history_json = ?,
                    disambiguator = ?,
                    first_mentioned_at = ?,
                    last_mentioned_at = ?,
                    updated_at = ?
                WHERE profile_id = active_profile() AND person_id = ?
                """,
                (
                    aliases_json,
                    new_pref_ref,
                    provenance,
                    facts.to_json(),
                    json.dumps(merged_hist, ensure_ascii=False),
                    disamb,
                    first_seen,
                    last_seen,
                    now_iso,
                    primary_id,
                ),
            )
            move_contact(conn, duplicate_id, primary_id)

            # Re-link episode-people rows safely without PK conflict, recording moved links for unmerge
            ep_links = conn.execute(
                "SELECT episode_id, role_in_episode FROM memory_episode_people "
                "WHERE profile_id = active_profile() AND person_id = ?",
                (duplicate_id,),
            ).fetchall()
            moved_ep_links: list[dict[str, str]] = []
            for link in ep_links:
                already_on_primary = conn.execute(
                    "SELECT 1 FROM memory_episode_people "
                    "WHERE profile_id = active_profile() AND episode_id = ? AND person_id = ?",
                    (link["episode_id"], primary_id),
                ).fetchone()
                moved_ep_links.append(
                    {
                        "episode_id": str(link["episode_id"]),
                        "role_in_episode": str(link["role_in_episode"]),
                        "was_already_on_primary": bool(already_on_primary),
                    }
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO memory_episode_people (profile_id, episode_id, person_id, role_in_episode)
                    VALUES (active_profile(), ?, ?, ?)
                    """,
                    (link["episode_id"], primary_id, link["role_in_episode"]),
                )
            conn.execute("DELETE FROM memory_episode_people WHERE profile_id = active_profile() AND person_id = ?", (duplicate_id,))

            # Re-link ongoing/historical threads referencing duplicate_id
            thread_rows = conn.execute("SELECT thread_id, people_ids_json FROM memory_threads "
                "WHERE profile_id = active_profile()").fetchall()
            moved_thread_ids: list[str] = []
            for tr in thread_rows:
                pids = [str(x) for x in _safe_json_list(tr["people_ids_json"])]
                if duplicate_id in pids:
                    moved_thread_ids.append(str(tr["thread_id"]))
                    updated_pids = []
                    for pid in pids:
                        mapped = primary_id if pid == duplicate_id else pid
                        if mapped not in updated_pids:
                            updated_pids.append(mapped)
                    conn.execute(
                        "UPDATE memory_threads SET people_ids_json = ?, updated_at = ? "
                        "WHERE profile_id = active_profile() AND thread_id = ?",
                        (json.dumps(updated_pids, ensure_ascii=False), now_iso, tr["thread_id"]),
                    )

            merge_snapshot = {
                "primary_id": primary_id,
                "added_aliases": added_aliases,
                "added_facts": added_facts,
                "previous_primary_preferred_reference": primary.preferred_reference,
                "merged_preferred_reference": new_pref_ref,
                "moved_episode_links": moved_ep_links,
                "moved_thread_ids": moved_thread_ids,
                "merged_at": now_iso,
            }

            # Mark duplicate as merged with reversible snapshot and remove from FTS5
            conn.execute(
                """
                UPDATE memory_people
                SET status = 'merged',
                    merged_into_person_id = ?,
                    merge_snapshot_json = ?,
                    updated_at = ?
                WHERE profile_id = active_profile() AND person_id = ?
                """,
                (primary_id, json.dumps(merge_snapshot, ensure_ascii=False), now_iso, duplicate_id),
            )
            self._sync_fts(
                conn,
                entity_id=duplicate_id,
                entity_type="person",
                title="",
                body="",
                is_searchable=False,
            )

            merged_person = self._row_to_person(
                conn.execute(_SELECT_PERSON, (primary_id,)).fetchone()
            )
            self._index_person_row(conn, merged_person)
            return merged_person

    def list_merged_people(self, primary_id: Optional[str] = None) -> list[PersonRecord]:
        """List person records that were previously merged (eligible for unmerge)."""
        with self._mm._transaction() as conn:
            if primary_id:
                rows = conn.execute(
                    "SELECT * FROM memory_people "
                    "WHERE profile_id = active_profile() AND status = 'merged' AND merged_into_person_id = ? ORDER BY updated_at DESC",
                    (primary_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memory_people "
                    "WHERE profile_id = active_profile() AND status = 'merged' ORDER BY updated_at DESC"
                ).fetchall()
            return [self._row_to_person(r) for r in rows]

    def unmerge_person(self, merged_person_id: str) -> tuple[PersonRecord, PersonRecord]:
        """Reversibly unmerge an incorrectly linked duplicate person record back to active.

        Returns ``(restored_person, updated_primary)``.
        """
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            m_row = conn.execute(
                _SELECT_PERSON, (merged_person_id,)
            ).fetchone()
            if m_row is None:
                raise KeyError(f"Person {merged_person_id!r} not found.")
            if str(m_row["status"]) != "merged" or not m_row["merged_into_person_id"]:
                raise ValueError(f"Person {merged_person_id!r} is not currently merged.")

            primary_id = str(m_row["merged_into_person_id"])
            p_row = conn.execute(
                _SELECT_PERSON, (primary_id,)
            ).fetchone()
            if p_row is None:
                raise KeyError(f"Primary person {primary_id!r} not found.")

            primary = self._row_to_person(p_row)
            snapshot = _safe_json_dict(m_row["merge_snapshot_json"]) if "merge_snapshot_json" in set(m_row.keys()) else {}

            added_aliases = [str(a) for a in snapshot.get("added_aliases", []) if str(a).strip()]
            if not added_aliases:
                # Fallback if merged prior to snapshot support
                dup_obj = self._row_to_person(m_row)
                added_aliases = [dup_obj.canonical_name, *dup_obj.aliases]

            names = primary.names
            names.give_back(added_aliases)
            from_merge = {_norm_key(n) for n in (*added_aliases, snapshot.get("merged_preferred_reference")) if n}
            if _norm_key(names.preferred) in from_merge:
                names.preferred = snapshot.get("previous_primary_preferred_reference")
            _, aliases_json, restored_pref, provenance = self._name_columns(names)
            facts = PersonFacts(primary.facts)
            facts.give_back(str(text) for text in snapshot.get("added_facts", []))

            conn.execute(
                """
                UPDATE memory_people
                SET aliases_json = ?,
                    preferred_reference = ?,
                    alias_provenance_json = ?,
                    relevant_context_json = ?,
                    updated_at = ?
                WHERE profile_id = active_profile() AND person_id = ?
                """,
                (aliases_json, restored_pref, provenance, facts.to_json(), now_iso, primary_id),
            )

            # Restore episode links that originated from the unmerged record
            for link in snapshot.get("moved_episode_links", []):
                ep_id = str(link.get("episode_id", ""))
                role = str(link.get("role_in_episode", "involved"))
                if not ep_id:
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO memory_episode_people (profile_id, episode_id, person_id, role_in_episode) VALUES (active_profile(), ?, ?, ?)",
                    (ep_id, merged_person_id, role),
                )
                if not link.get("was_already_on_primary", False):
                    conn.execute(
                        "DELETE FROM memory_episode_people "
                        "WHERE profile_id = active_profile() AND episode_id = ? AND person_id = ?",
                        (ep_id, primary_id),
                    )

            # Restore thread links that originated from the unmerged record
            for th_id in snapshot.get("moved_thread_ids", []):
                tr = conn.execute(
                    "SELECT people_ids_json FROM memory_threads "
                    "WHERE profile_id = active_profile() AND thread_id = ?",
                    (th_id,),
                ).fetchone()
                if tr is None:
                    continue
                pids = [str(x) for x in _safe_json_list(tr["people_ids_json"])]
                if merged_person_id not in pids:
                    pids.append(merged_person_id)
                conn.execute(
                    "UPDATE memory_threads SET people_ids_json = ?, updated_at = ? "
                    "WHERE profile_id = active_profile() AND thread_id = ?",
                    (json.dumps(pids, ensure_ascii=False), now_iso, th_id),
                )

            # Reactivate the unmerged person
            conn.execute(
                """
                UPDATE memory_people
                SET status = 'active',
                    merged_into_person_id = NULL,
                    merge_snapshot_json = NULL,
                    updated_at = ?
                WHERE profile_id = active_profile() AND person_id = ?
                """,
                (now_iso, merged_person_id),
            )
            restored = self._row_to_person(
                conn.execute(_SELECT_PERSON, (merged_person_id,)).fetchone()
            )
            updated_primary = self._row_to_person(
                conn.execute(_SELECT_PERSON, (primary_id,)).fetchone()
            )
            self._index_person_row(conn, restored)
            self._index_person_row(conn, updated_primary)
            return restored, updated_primary

    def archive_person(self, person_id: str) -> bool:
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "UPDATE memory_people SET status = 'archived', updated_at = ? "
                "WHERE profile_id = active_profile() AND person_id = ? AND status != 'deleted'",
                (now_iso, person_id),
            )
            if cur.rowcount:
                self._sync_fts(conn, entity_id=person_id, entity_type="person", title="", body="", is_searchable=False)
                return True
            return False

    def delete_person(self, person_id: str) -> bool:
        """Delete a person record while preserving linked episodic memories cleanly."""
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "UPDATE memory_people SET status = 'deleted', updated_at = ? "
                "WHERE profile_id = active_profile() AND person_id = ?",
                (now_iso, person_id),
            )
            if cur.rowcount:
                conn.execute("DELETE FROM memory_episode_people WHERE profile_id = active_profile() AND person_id = ?", (person_id,))
                forget_contact(conn, person_id)
                # Detach from ongoing/historical threads without deleting the threads themselves
                thread_rows = conn.execute("SELECT thread_id, people_ids_json FROM memory_threads "
                "WHERE profile_id = active_profile()").fetchall()
                for tr in thread_rows:
                    pids = [str(x) for x in _safe_json_list(tr["people_ids_json"])]
                    if person_id in pids:
                        remaining_pids = [pid for pid in pids if pid != person_id]
                        conn.execute(
                            "UPDATE memory_threads SET people_ids_json = ?, updated_at = ? "
                            "WHERE profile_id = active_profile() AND thread_id = ?",
                            (json.dumps(remaining_pids, ensure_ascii=False), now_iso, tr["thread_id"]),
                        )
                self._sync_fts(conn, entity_id=person_id, entity_type="person", title="", body="", is_searchable=False)
                return True
            return False

    def resolve_person_references(
        self,
        query: str,
        *,
        history: Optional[Sequence[dict[str, str]]] = None,
        active_threads: Optional[Sequence[ThreadRecord]] = None,
    ) -> EntityResolutionResult:
        """Resolve names, aliases, relationship labels, and pronouns cleanly.

        NEVER guesses when two or more active people match ambiguously.
        """
        text = (query or "").strip()
        if not text:
            return EntityResolutionResult()

        people = self.list_people(status="active", limit=100)
        if not people:
            return EntityResolutionResult()

        q_low = text.lower()
        q_tokens = set(_tokenize_fts(q_low))

        # --- Pass 1: Direct canonical name, preferred_reference, or alias match in current query ---
        named, rivals = self._people_named(text, people, history)
        if rivals:
            labels = " atau ".join(p.display_label for p in rivals[:3])
            return EntityResolutionResult(
                ambiguous=True,
                ambiguous_candidates=tuple(rivals[:4]),
                resolution_method="ambiguous_same_name",
                clarification_hint=(
                    f"Ada lebih dari satu orang bernama sama ({labels}). "
                    "Tanyakan klarifikasi singkat siapa yang dimaksud tanpa menebak."
                ),
            )
        if named:
            return EntityResolutionResult(
                matched_people=tuple(named),
                resolution_method="name_or_alias" if len(named) == 1 else "multiple_named",
            )

        # --- Pass 2: Relationship phrase match ("mantanku", "pacarku", "ibuku", ...) ---
        for pat, rel_targets in _RELATIONSHIP_QUERY_MAP:
            if pat.search(text):
                rel_matches = [p for p in people if p.relationship_to_user in rel_targets]
                if len(rel_matches) == 1:
                    return EntityResolutionResult(
                        matched_people=(rel_matches[0],),
                        resolution_method="relationship_label",
                    )
                if len(rel_matches) > 1:
                    narrowed = self._narrow_by_context_hints(rel_matches, q_low, history)
                    if len(narrowed) == 1:
                        return EntityResolutionResult(
                            matched_people=(narrowed[0],),
                            resolution_method="relationship_disambiguated",
                        )
                    labels = " atau ".join(p.display_label for p in rel_matches[:3])
                    return EntityResolutionResult(
                        ambiguous=True,
                        ambiguous_candidates=tuple(rel_matches[:4]),
                        resolution_method="ambiguous_relationship",
                        clarification_hint=(
                            f"Ada lebih dari satu orang dengan peran tersebut ({labels}). "
                            "Tanyakan klarifikasi singkat siapa yang dimaksud."
                        ),
                    )

        # --- Pass 3: Pronoun / anaphora ("dia", "orang itu", "mereka") ---
        if _PRONOUN_REF_RE.search(text):
            # 3a. Check recent in-session conversation history first
            if history:
                hist_matches: list[PersonRecord] = []
                for turn in reversed(list(history)[-6:]):
                    named, rivals = self._people_named(str(turn.get("content", "") or ""), people, None)
                    hist_matches = [*named, *rivals]
                    if hist_matches:
                        break
                if len(hist_matches) == 1:
                    return EntityResolutionResult(
                        matched_people=(hist_matches[0],),
                        resolution_method="pronoun_recent_history",
                        matched_via_pronoun=True,
                    )
                if len(hist_matches) > 1:
                    labels = " atau ".join(p.display_label for p in hist_matches[:3])
                    return EntityResolutionResult(
                        ambiguous=True,
                        ambiguous_candidates=tuple(hist_matches[:4]),
                        resolution_method="ambiguous_pronoun_history",
                        clarification_hint=(
                            f"Kata ganti merujuk secara ambigu antara {labels}. "
                            "Tanyakan klarifikasi singkat siapa yang dimaksud."
                        ),
                    )

            # 3b. Cross-session pronoun resolution via active ongoing threads
            threads = (
                list(active_threads)
                if active_threads is not None
                else self.list_threads(status="ongoing", limit=10)
            )
            people_by_id = {p.person_id: p for p in people}
            thread_people: list[PersonRecord] = []
            scored_threads: list[tuple[int, ThreadRecord]] = []
            for th in threads:
                th_tokens = set(_tokenize_fts(f"{th.title} {th.last_known_context} {th.topic}"))
                overlap = len(q_tokens & th_tokens)
                if th.people_ids:
                    scored_threads.append((overlap, th))
                for pid in th.people_ids:
                    p = people_by_id.get(pid)
                    if p is not None and p not in thread_people:
                        thread_people.append(p)

            # If query keywords specifically overlap ONE thread, use its linked people
            if scored_threads:
                scored_threads.sort(key=lambda pair: (pair[0], pair[1].last_discussed_at), reverse=True)
                best_overlap, best_th = scored_threads[0]
                second_overlap = scored_threads[1][0] if len(scored_threads) > 1 else -1
                if best_overlap > 0 and best_overlap > second_overlap:
                    linked = [people_by_id[pid] for pid in best_th.people_ids if pid in people_by_id]
                    if len(linked) == 1:
                        return EntityResolutionResult(
                            matched_people=(linked[0],),
                            resolution_method="pronoun_thread_topic_match",
                            matched_via_pronoun=True,
                        )

            if len(thread_people) == 1:
                return EntityResolutionResult(
                    matched_people=(thread_people[0],),
                    resolution_method="pronoun_single_ongoing_thread",
                    matched_via_pronoun=True,
                )
            if len(thread_people) > 1:
                labels = " atau ".join(p.display_label for p in thread_people[:3])
                return EntityResolutionResult(
                    ambiguous=True,
                    ambiguous_candidates=tuple(thread_people[:4]),
                    resolution_method="ambiguous_pronoun_threads",
                    clarification_hint=(
                        f"Ada beberapa orang dalam topik berjalan ({labels}). "
                        "Tanyakan klarifikasi singkat siapa yang dimaksud daripada menebak."
                    ),
                )

            # 3c. Fallback when no ongoing thread exists: only resolve if exactly 1 active person exists
            if len(people) == 1:
                return EntityResolutionResult(
                    matched_people=(people[0],),
                    resolution_method="pronoun_sole_active_person",
                    matched_via_pronoun=True,
                )
            if len(people) > 1:
                labels = " atau ".join(p.display_label for p in people[:3])
                return EntityResolutionResult(
                    ambiguous=True,
                    ambiguous_candidates=tuple(people[:4]),
                    resolution_method="ambiguous_pronoun_multiple_people",
                    clarification_hint=(
                        f"Kata ganti 'dia' belum jelas merujuk ke siapa ({labels}). "
                        "Tanyakan klarifikasi singkat tanpa menebak."
                    ),
                )

        return EntityResolutionResult()

    def _people_named(
        self,
        text: str,
        people: Sequence[PersonRecord],
        history: Optional[Sequence[dict[str, str]]],
    ) -> tuple[list[PersonRecord], list[PersonRecord]]:
        """``(who is named, who shares that name with somebody else)``.

        Two people called Rina are told apart by the words around the name, if at all.
        """
        found = [(people[i], spans) for i, spans in who_is_named(text, [p.all_names for p in people])]
        named: list[PersonRecord] = []
        rivals: list[PersonRecord] = []
        for person, spans in found:
            same = [other for other, theirs in found if theirs & spans]
            if len(same) > 1:
                likely = self._narrow_by_context_hints(same, text.lower(), history)
                if len(likely) > 1:
                    rivals.append(person)
                    continue
                if likely[0] is not person:
                    continue
            named.append(person)
        return named, rivals

    @staticmethod
    def _narrow_by_context_hints(
        candidates: Sequence[PersonRecord],
        query_lower: str,
        history: Optional[Sequence[dict[str, str]]] = None,
    ) -> list[PersonRecord]:
        """Try narrowing same-name/same-role candidates via explicit disambiguator keywords."""
        combined_text = query_lower
        if history:
            recent = " ".join(str(t.get("content", "") or "") for t in list(history)[-3:]).lower()
            combined_text = f"{query_lower} {recent}"

        tokens = set(_tokenize_fts(combined_text))
        scored: list[tuple[int, PersonRecord]] = []
        for p in candidates:
            hint_text = " ".join(
                part
                for part in (
                    p.disambiguator or "",
                    p.relationship_to_user,
                    RELATIONSHIP_DISPLAY_ID.get(p.relationship_to_user, ""),
                    " ".join(p.relevant_context),
                )
                if part
            ).lower()
            hint_tokens = set(_tokenize_fts(hint_text))
            overlap = len(tokens & hint_tokens)
            # Also handle semantic shortcuts ("kampus"/"kuliah" -> classmate, "kantor"/"kerja" -> colleague)
            if p.relationship_to_user == "classmate" and ({"kampus", "kuliah", "kelas", "skripsi"} & tokens):
                overlap += 2
            if p.relationship_to_user == "colleague" and ({"kantor", "kerja", "tim", "proyek"} & tokens):
                overlap += 2
            if overlap > 0:
                scored.append((overlap, p))

        if not scored:
            return list(candidates)
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_score = scored[0][0]
        top_matches = [p for sc, p in scored if sc == top_score]
        return top_matches

    # ------------------------------------------------------------------
    # 3. Episodic Memory
    # ------------------------------------------------------------------

    def _hydrate_episode(self, conn: sqlite3.Connection, row: sqlite3.Row) -> EpisodeRecord:
        ep_id = str(row["episode_id"])
        linked_rows = conn.execute(
            """
            SELECT p.person_id, p.canonical_name
            FROM memory_episode_people ep
            JOIN memory_people p ON p.person_id = ep.person_id AND p.profile_id = active_profile()
            WHERE ep.profile_id = active_profile() AND ep.episode_id = ?
            """,
            (ep_id,),
        ).fetchall()
        pids = tuple(str(r["person_id"]) for r in linked_rows)
        pnames = tuple(str(r["canonical_name"]) for r in linked_rows)
        keys = set(row.keys())
        return EpisodeRecord(
            episode_id=ep_id,
            occurred_date=str(row["occurred_date"]),
            topic=str(row["topic"]),
            summary=str(row["summary"]),
            user_stated_feelings=row["user_stated_feelings"],
            user_intent=row["user_intent"],
            unresolved_context=row["unresolved_context"],
            importance=str(row["importance"]),
            status=str(row["status"]),
            people_ids=pids,
            people_names=pnames,
            source_request_id=row["source_request_id"],
            confidence=float(row["confidence"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            extraction_provenance=(
                str(row["extraction_provenance"])
                if "extraction_provenance" in keys and row["extraction_provenance"]
                else "automatic"
            ),
            requested_continuation=(
                row["requested_continuation"] if "requested_continuation" in keys else None
            ),
            linked_thread_id=(
                row["linked_thread_id"] if "linked_thread_id" in keys else None
            ),
            persistence_status=(
                str(row["persistence_status"])
                if "persistence_status" in keys and row["persistence_status"]
                else "committed"
            ),
            idempotency_key=(
                row["idempotency_key"] if "idempotency_key" in keys else None
            ),
            resolution_state=(
                str(row["resolution_state"])
                if "resolution_state" in keys and row["resolution_state"]
                else str(row["status"])
            ),
            background_context=(
                row["background_context"] if "background_context" in keys else None
            ),
            key_facts=tuple(
                str(x)
                for x in _safe_json_list(row["key_facts_json"] if "key_facts_json" in keys else "[]")
                if str(x).strip()
            ),
            chronology=tuple(
                dict(x)
                for x in _safe_json_list(row["chronology_json"] if "chronology_json" in keys else "[]")
                if isinstance(x, dict)
            ),
            user_perspective=(
                row["user_perspective"] if "user_perspective" in keys else None
            ),
            user_concerns=(
                row["user_concerns"] if "user_concerns" in keys else None
            ),
            already_discussed=tuple(
                str(x)
                for x in _safe_json_list(
                    row["already_discussed_json"] if "already_discussed_json" in keys else "[]"
                )
                if str(x).strip()
            ),
            latest_development=(
                row["latest_development"] if "latest_development" in keys else None
            ),
            uncertainty_notes=(
                row["uncertainty_notes"] if "uncertainty_notes" in keys else None
            ),
            attribution=row["attribution_json"],
        )

    def _index_episode_row(self, conn: sqlite3.Connection, ep: EpisodeRecord) -> None:
        title = f"{ep.topic} {' '.join(ep.people_names)}".strip()
        body = " ".join(
            part
            for part in (
                ep.summary,
                ep.background_context or "",
                " ".join(ep.key_facts),
                ep.user_perspective or "",
                ep.user_concerns or "",
                ep.user_stated_feelings or "",
                ep.latest_development or "",
                ep.unresolved_context or "",
                ep.occurred_date,
            )
            if part
        )
        self._sync_fts(
            conn,
            entity_id=ep.episode_id,
            entity_type="episode",
            title=title,
            body=body,
            is_searchable=(ep.status in ("active", "resolved")),
        )

    @staticmethod
    def _insert_episode_revision(
        conn: sqlite3.Connection,
        *,
        episode_id: str,
        change_type: str,
        previous_summary: Optional[str],
        new_summary: str,
        previous_latest_development: Optional[str] = None,
        new_latest_development: Optional[str] = None,
        reason: Optional[str] = None,
        source_request_id: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> None:
        v_row = conn.execute(
            "SELECT COALESCE(MAX(version_number), 0) FROM memory_episode_revisions "
            "WHERE profile_id = active_profile() AND episode_id = ?",
            (episode_id,),
        ).fetchone()
        next_ver = (int(v_row[0]) if v_row is not None else 0) + 1
        conn.execute(
            """
            INSERT INTO memory_episode_revisions (
                profile_id, revision_id, episode_id, version_number, change_type,
                previous_summary, new_summary, previous_latest_development,
                new_latest_development, reason, source_request_id, created_at
            ) VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                episode_id,
                next_ver,
                (change_type or "updated")[:40],
                previous_summary,
                new_summary,
                previous_latest_development,
                new_latest_development,
                _clean_text(reason, max_len=200) or None if reason else None,
                source_request_id,
                created_at or _utc_now_iso(),
            ),
        )

    def record_episode(
        self,
        *,
        topic: str,
        summary: str,
        people_ids: Sequence[str] = (),
        user_stated_feelings: Optional[str] = None,
        user_intent: Optional[str] = None,
        unresolved_context: Optional[str] = None,
        importance: str = "medium",
        occurred_date: Optional[str] = None,
        source_request_id: Optional[str] = None,
        confidence: float = 0.85,
        extraction_provenance: str = "automatic",
        requested_continuation: Optional[str] = None,
        linked_thread_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        resolution_state: Optional[str] = None,
        background_context: Optional[str] = None,
        key_facts: Sequence[str] = (),
        chronology: Sequence[dict[str, str]] = (),
        user_perspective: Optional[str] = None,
        user_concerns: Optional[str] = None,
        already_discussed: Sequence[str] = (),
        latest_development: Optional[str] = None,
        uncertainty_notes: Optional[str] = None,
        attribution: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> tuple[EpisodeRecord, str]:
        """Store a concise structured episode summary (episode-scoped, non-clinical)."""
        import hashlib
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        self._mm.require_persistence()
        clean_summary = _clean_text(summary, max_len=480)
        if len(clean_summary) < 6:
            raise MemoryPolicyRejectedError("invalid_episode_summary", "Ringkasan cerita terlalu pendek.")

        for field_text in (
            clean_summary,
            user_stated_feelings,
            unresolved_context,
            requested_continuation,
            background_context,
            user_perspective,
            user_concerns,
            latest_development,
        ):
            if field_text:
                v = self.policy.contains_sensitive_or_prohibited_content(field_text)
                if v is not None:
                    raise MemoryPolicyRejectedError(v[0], v[1])

        clean_topic = _clean_text(topic or "general", max_len=60).lower().replace(" ", "_")
        clean_feelings = _clean_text(user_stated_feelings, max_len=140) or None
        clean_intent = _clean_text(user_intent, max_len=100) or None
        clean_unresolved = _clean_text(unresolved_context, max_len=280) or None
        clean_cont = _clean_text(requested_continuation, max_len=220) or None
        clean_prov = _clean_text(extraction_provenance or "automatic", max_len=40).lower()
        clean_res_state = (
            _clean_text(resolution_state, max_len=24).lower()
            if resolution_state
            else ("unresolved" if (clean_unresolved or clean_cont) else "active")
        )
        clean_bg = _clean_text(background_context, max_len=360) or None
        clean_persp = _clean_text(user_perspective, max_len=240) or None
        clean_concerns = _clean_text(user_concerns, max_len=240) or None
        clean_latest = _clean_text(latest_development, max_len=280) or None
        clean_uncert = _clean_text(uncertainty_notes, max_len=220) or None

        clean_facts: list[str] = []
        for f in key_facts:
            cf = _clean_text(f, max_len=180)
            if cf and _norm_key(cf) not in {_norm_key(x) for x in clean_facts}:
                v = self.policy.contains_sensitive_or_prohibited_content(cf)
                if v is not None:
                    raise MemoryPolicyRejectedError(v[0], v[1])
                clean_facts.append(cf)
        clean_facts = clean_facts[:10]

        clean_discussed: list[str] = []
        for d in already_discussed:
            cd = _clean_text(d, max_len=200)
            if cd and _norm_key(cd) not in {_norm_key(x) for x in clean_discussed}:
                clean_discussed.append(cd)
        clean_discussed = clean_discussed[:8]

        imp = importance.strip().lower() if importance else "medium"
        if imp not in ("low", "medium", "high"):
            imp = "medium"

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="microseconds")
        occ_date = (occurred_date or now_dt.date().isoformat()).strip()[:32]

        clean_chrono: list[dict[str, str]] = []
        if chronology:
            for entry in chronology[:12]:
                if isinstance(entry, dict) and str(entry.get("event", "")).strip():
                    clean_chrono.append(
                        {
                            "date": str(entry.get("date") or occ_date)[:32],
                            "stage": str(entry.get("stage") or "event")[:32],
                            "event": _clean_text(str(entry.get("event")), max_len=220),
                        }
                    )
        else:
            clean_chrono.append(
                {"date": occ_date, "stage": "initial", "event": _clean_text(clean_summary, max_len=220)}
            )

        conf = round(max(0.0, min(1.0, float(confidence))), 4)
        unique_pids = list(dict.fromkeys(str(pid) for pid in people_ids if pid))
        idem_key = (
            idempotency_key.strip()[:64]
            if idempotency_key and idempotency_key.strip()
            else hashlib.sha256(
                f"{clean_topic}|{_norm_key(clean_summary)}".encode("utf-8")
            ).hexdigest()[:32]
        )

        with self._mm._transaction() as conn:
            # 1. Idempotency check (prevents duplicate episodes on retries / sync+async double-run)
            if idem_key:
                idem_row = conn.execute(
                    """
                    SELECT * FROM memory_episodes
                    WHERE profile_id = active_profile() AND idempotency_key = ? AND status != 'deleted'
                    LIMIT 1
                    """,
                    (idem_key,),
                ).fetchone()
                if idem_row is not None:
                    ep = self._hydrate_episode(conn, idem_row)
                    return ep, "duplicate"

            # 2. Check for exact normalized duplicate active episode
            dup_rows = conn.execute(
                """
                SELECT * FROM memory_episodes
                WHERE profile_id = active_profile() AND status = 'active' AND topic = ?
                ORDER BY updated_at DESC LIMIT 10
                """,
                (clean_topic,),
            ).fetchall()
            for dr in dup_rows:
                if _norm_key(str(dr["summary"])) == _norm_key(clean_summary):
                    ep = self._hydrate_episode(conn, dr)
                    return ep, "duplicate"

            ep_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO memory_episodes (
                    profile_id, episode_id, occurred_date, topic, summary, user_stated_feelings,
                    user_intent, unresolved_context, importance, status,
                    source_request_id, confidence, created_at, updated_at,
                    extraction_provenance, requested_continuation, linked_thread_id,
                    persistence_status, idempotency_key, resolution_state,
                    background_context, key_facts_json, chronology_json,
                    user_perspective, user_concerns, already_discussed_json,
                    latest_development, uncertainty_notes, attribution_json
                )
                VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, 'committed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ep_id,
                    occ_date,
                    clean_topic,
                    clean_summary,
                    clean_feelings,
                    clean_intent,
                    clean_unresolved,
                    imp,
                    source_request_id,
                    conf,
                    now_iso,
                    now_iso,
                    clean_prov,
                    clean_cont,
                    linked_thread_id,
                    idem_key,
                    clean_res_state,
                    clean_bg,
                    json.dumps(clean_facts, ensure_ascii=False),
                    json.dumps(clean_chrono, ensure_ascii=False),
                    clean_persp,
                    clean_concerns,
                    json.dumps(clean_discussed, ensure_ascii=False),
                    clean_latest,
                    clean_uncert,
                    attribution,
                ),
            )
            for pid in unique_pids:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO memory_episode_people (profile_id, episode_id, person_id, role_in_episode)
                    VALUES (active_profile(), ?, ?, 'involved')
                    """,
                    (ep_id, pid),
                )
            self._insert_episode_revision(
                conn,
                episode_id=ep_id,
                change_type="created",
                previous_summary=None,
                new_summary=clean_summary,
                previous_latest_development=None,
                new_latest_development=clean_latest,
                reason=f"Sumber: {clean_prov}",
                source_request_id=source_request_id,
                created_at=now_iso,
            )
            row = conn.execute(_SELECT_EPISODE, (ep_id,)).fetchone()
            ep = self._hydrate_episode(conn, row)
            self._index_episode_row(conn, ep)
            return ep, "saved"

    def append_episode_development(
        self,
        episode_id: str,
        *,
        development_text: str,
        new_facts: Sequence[str] = (),
        new_perspective: Optional[str] = None,
        new_feelings: Optional[str] = None,
        new_unresolved: Optional[str] = None,
        requested_continuation: Optional[str] = None,
        extraction_provenance: Optional[str] = None,
        change_type: str = "session_development",
        reason: Optional[str] = None,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> EpisodeRecord:
        """Evolve an existing episode with a new development while preserving original context & history."""
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        self._mm.require_persistence()
        clean_dev = _clean_text(development_text, max_len=280)
        if len(clean_dev) < 4:
            raise MemoryPolicyRejectedError("invalid_development", "Ringkasan perkembangan terlalu pendek.")
        for field_text in (clean_dev, new_perspective, new_feelings, new_unresolved):
            if field_text:
                v = self.policy.contains_sensitive_or_prohibited_content(field_text)
                if v is not None:
                    raise MemoryPolicyRejectedError(v[0], v[1])

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="microseconds")
        dev_date = now_dt.date().isoformat()

        with self._mm._transaction() as conn:
            row = conn.execute(_SELECT_EPISODE, (episode_id,)).fetchone()
            if row is None:
                raise KeyError(f"Episode {episode_id!r} not found.")
            existing = self._hydrate_episode(conn, row)

            # Preserve original background_context if not yet populated
            bg = existing.background_context or existing.summary

            facts = list(existing.key_facts)
            seen_facts = {_norm_key(x) for x in facts}
            for nf in new_facts:
                cnf = _clean_text(nf, max_len=180)
                if cnf and _norm_key(cnf) not in seen_facts:
                    v = self.policy.contains_sensitive_or_prohibited_content(cnf)
                    if v is not None:
                        raise MemoryPolicyRejectedError(v[0], v[1])
                    facts.append(cnf)
                    seen_facts.add(_norm_key(cnf))
            facts = facts[:10]

            chrono = [dict(c) for c in existing.chronology]
            if not chrono or _norm_key(str(chrono[-1].get("event", ""))) != _norm_key(clean_dev):
                chrono.append({"date": dev_date, "stage": change_type[:24], "event": clean_dev})
            chrono = chrono[-12:]

            discussed = list(existing.already_discussed)
            if _norm_key(clean_dev) not in {_norm_key(x) for x in discussed}:
                discussed.append(clean_dev[:200])
            discussed = discussed[-8:]

            persp = _clean_text(new_perspective, max_len=240) if new_perspective else existing.user_perspective
            feel = _clean_text(new_feelings, max_len=140) if new_feelings else existing.user_stated_feelings
            unres = _clean_text(new_unresolved, max_len=280) if new_unresolved else existing.unresolved_context
            cont = _clean_text(requested_continuation, max_len=220) if requested_continuation else existing.requested_continuation
            prov = extraction_provenance or existing.extraction_provenance

            conn.execute(
                """
                UPDATE memory_episodes
                SET background_context = ?,
                    key_facts_json = ?,
                    chronology_json = ?,
                    user_perspective = ?,
                    user_stated_feelings = ?,
                    unresolved_context = ?,
                    requested_continuation = ?,
                    already_discussed_json = ?,
                    latest_development = ?,
                    extraction_provenance = ?,
                    importance = 'high',
                    updated_at = ?
                WHERE profile_id = active_profile() AND episode_id = ?
                """,
                (
                    bg,
                    json.dumps(facts, ensure_ascii=False),
                    json.dumps(chrono, ensure_ascii=False),
                    persp,
                    feel,
                    unres,
                    cont,
                    json.dumps(discussed, ensure_ascii=False),
                    clean_dev,
                    prov,
                    now_iso,
                    episode_id,
                ),
            )
            self._insert_episode_revision(
                conn,
                episode_id=episode_id,
                change_type=change_type,
                previous_summary=existing.summary,
                new_summary=existing.summary,
                previous_latest_development=existing.latest_development,
                new_latest_development=clean_dev,
                reason=reason or "Perkembangan baru pada cerita berjalan.",
                source_request_id=source_request_id,
                created_at=now_iso,
            )
            updated_row = conn.execute(
                _SELECT_EPISODE, (episode_id,)
            ).fetchone()
            ep = self._hydrate_episode(conn, updated_row)
            self._index_episode_row(conn, ep)
            return ep

    def list_episode_revisions(self, episode_id: str, *, limit: int = 20) -> list[EpisodeRevision]:
        """Return versioned revision history for an episodic memory (newest first)."""
        with self._mm._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memory_episode_revisions
                WHERE profile_id = active_profile() AND episode_id = ?
                ORDER BY version_number DESC
                LIMIT ?
                """,
                (episode_id, max(1, int(limit))),
            ).fetchall()
            return [
                EpisodeRevision(
                    revision_id=str(r["revision_id"]),
                    episode_id=str(r["episode_id"]),
                    version_number=int(r["version_number"]),
                    change_type=str(r["change_type"]),
                    previous_summary=r["previous_summary"],
                    new_summary=str(r["new_summary"]),
                    previous_latest_development=r["previous_latest_development"],
                    new_latest_development=r["new_latest_development"],
                    reason=r["reason"],
                    source_request_id=r["source_request_id"],
                    created_at=str(r["created_at"]),
                )
                for r in rows
            ]

    def link_episode_to_thread(self, episode_id: str, thread_id: str) -> None:
        """Link an episode to its ongoing conversation thread inside SQLite."""
        with self._mm._transaction() as conn:
            conn.execute(
                "UPDATE memory_episodes SET linked_thread_id = ?, updated_at = ? "
                "WHERE profile_id = active_profile() AND episode_id = ?",
                (thread_id, _utc_now_iso(), episode_id),
            )

    def update_episode(
        self,
        episode_id: str,
        *,
        topic: Optional[str] = None,
        summary: Optional[str] = None,
        user_stated_feelings: Optional[str] = None,
        user_intent: Optional[str] = None,
        unresolved_context: Optional[str] = None,
        importance: Optional[str] = None,
        status: Optional[str] = None,
    ) -> EpisodeRecord:
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            row = conn.execute(_SELECT_EPISODE, (episode_id,)).fetchone()
            if row is None:
                raise KeyError(f"Episode {episode_id!r} not found.")
            existing = self._hydrate_episode(conn, row)

            new_summary = existing.summary
            if summary is not None:
                cs = _clean_text(summary, max_len=360)
                v = self.policy.contains_sensitive_or_prohibited_content(cs)
                if v is not None:
                    raise MemoryPolicyRejectedError(v[0], v[1])
                new_summary = cs

            new_feelings = existing.user_stated_feelings
            if user_stated_feelings is not None:
                cf = _clean_text(user_stated_feelings, max_len=140) or None
                if cf:
                    v = self.policy.contains_sensitive_or_prohibited_content(cf)
                    if v is not None:
                        raise MemoryPolicyRejectedError(v[0], v[1])
                new_feelings = cf

            new_unresolved = existing.unresolved_context
            if unresolved_context is not None:
                cu = _clean_text(unresolved_context, max_len=240) or None
                if cu:
                    v = self.policy.contains_sensitive_or_prohibited_content(cu)
                    if v is not None:
                        raise MemoryPolicyRejectedError(v[0], v[1])
                new_unresolved = cu

            new_topic = _clean_text(topic, 60).lower().replace(" ", "_") if topic else existing.topic
            new_intent = _clean_text(user_intent, 100) if user_intent is not None else existing.user_intent
            new_imp = importance.strip().lower() if importance in ("low", "medium", "high") else existing.importance
            new_status = status if status in ("active", "resolved", "archived", "deleted") else existing.status

            conn.execute(
                """
                UPDATE memory_episodes
                SET topic = ?, summary = ?, user_stated_feelings = ?, user_intent = ?,
                    unresolved_context = ?, importance = ?, status = ?, updated_at = ?
                WHERE profile_id = active_profile() AND episode_id = ?
                """,
                (
                    new_topic,
                    new_summary,
                    new_feelings,
                    new_intent,
                    new_unresolved,
                    new_imp,
                    new_status,
                    now_iso,
                    episode_id,
                ),
            )
            if new_summary != existing.summary or new_status != existing.status:
                self._insert_episode_revision(
                    conn,
                    episode_id=episode_id,
                    change_type="user_edit" if new_summary != existing.summary else "status_change",
                    previous_summary=existing.summary,
                    new_summary=new_summary,
                    previous_latest_development=existing.latest_development,
                    new_latest_development=existing.latest_development,
                    reason=(
                        "Pembaruan ringkasan cerita."
                        if new_summary != existing.summary
                        else f"Status berubah menjadi {new_status}."
                    ),
                    created_at=now_iso,
                )
            updated = self._hydrate_episode(
                conn, conn.execute(_SELECT_EPISODE, (episode_id,)).fetchone()
            )
            self._index_episode_row(conn, updated)
            return updated

    def mark_episode_resolved(self, episode_id: str, resolution_note: str = "") -> EpisodeRecord:
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            row = conn.execute(_SELECT_EPISODE, (episode_id,)).fetchone()
            if row is None:
                raise KeyError(f"Episode {episode_id!r} not found.")
            existing = self._hydrate_episode(conn, row)
            note = _clean_text(resolution_note, max_len=140)
            new_summary = existing.summary
            if note and note.lower() not in existing.summary.lower():
                new_summary = _clean_text(f"{existing.summary} [Selesai: {note}]", max_len=360)
            conn.execute(
                """
                UPDATE memory_episodes
                SET status = 'resolved', summary = ?, unresolved_context = NULL, updated_at = ?
                WHERE profile_id = active_profile() AND episode_id = ?
                """,
                (new_summary, now_iso, episode_id),
            )
            if new_summary != existing.summary or new_status != existing.status:
                self._insert_episode_revision(
                    conn,
                    episode_id=episode_id,
                    change_type="user_edit" if new_summary != existing.summary else "status_change",
                    previous_summary=existing.summary,
                    new_summary=new_summary,
                    previous_latest_development=existing.latest_development,
                    new_latest_development=existing.latest_development,
                    reason=(
                        "Pembaruan ringkasan cerita."
                        if new_summary != existing.summary
                        else f"Status berubah menjadi {new_status}."
                    ),
                    created_at=now_iso,
                )
            updated = self._hydrate_episode(
                conn, conn.execute(_SELECT_EPISODE, (episode_id,)).fetchone()
            )
            self._index_episode_row(conn, updated)
            return updated

    def archive_episode(self, episode_id: str) -> bool:
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "UPDATE memory_episodes SET status = 'archived', updated_at = ? "
                "WHERE profile_id = active_profile() AND episode_id = ?",
                (now_iso, episode_id),
            )
            if cur.rowcount:
                self._sync_fts(conn, entity_id=episode_id, entity_type="episode", title="", body="", is_searchable=False)
                return True
            return False

    def delete_episode(self, episode_id: str) -> bool:
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "UPDATE memory_episodes SET status = 'deleted', updated_at = ? "
                "WHERE profile_id = active_profile() AND episode_id = ?",
                (now_iso, episode_id),
            )
            if cur.rowcount:
                self._sync_fts(conn, entity_id=episode_id, entity_type="episode", title="", body="", is_searchable=False)
                return True
            return False

    def list_episodes(
        self,
        *,
        status: str = "active",
        person_id: Optional[str] = None,
        topic: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: int = 100,
    ) -> list[EpisodeRecord]:
        clauses: list[str] = ["e.profile_id = active_profile()"]
        params: list[Any] = []
        join_sql = ""

        if person_id:
            join_sql = "JOIN memory_episode_people ep ON ep.episode_id = e.episode_id"
            clauses.append("ep.person_id = ?")
            params.append(person_id)

        if status == "non_deleted":
            clauses.append("e.status IN ('active', 'resolved', 'archived')")
        elif status and status != "all":
            clauses.append("e.status = ?")
            params.append(status)
        else:
            clauses.append("e.status != 'deleted'")

        if topic:
            clauses.append("e.topic = ?")
            params.append(topic.strip().lower())

        if search_query and search_query.strip():
            like = f"%{search_query.strip().lower()}%"
            clauses.append(
                "(LOWER(e.summary) LIKE ? OR LOWER(e.topic) LIKE ? "
                "OR LOWER(COALESCE(e.unresolved_context, '')) LIKE ?)"
            )
            params.extend([like, like, like])

        params.append(max(1, int(limit)))

        with self._mm._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT e.* FROM memory_episodes e
                {join_sql}
                WHERE {' AND '.join(clauses)}
                ORDER BY e.updated_at DESC, e.occurred_date DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._hydrate_episode(conn, r) for r in rows]

    def link_stories(
        self, person_ids: Optional[Collection[str]] = None
    ) -> list[tuple[EpisodeRecord, PersonRecord]]:
        """Connect stored stories with the people they name. Returns the new links.

        A story can be older than the profile of somebody in it. Only links are added: no
        story is made or changed. Stories that wait for a review of whose they are, and
        names that two people share, are left alone.
        """
        people = self.list_people(status="active", limit=200)
        if person_ids is not None and not any(p.person_id in person_ids for p in people):
            return []
        new_links: list[tuple[EpisodeRecord, PersonRecord]] = []
        with self._mm._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memory_episodes
                WHERE profile_id = active_profile() AND status IN ('active', 'resolved')
                  AND episode_id NOT IN (
                      SELECT record_id FROM profile_ownership_review
                      WHERE table_name = 'memory_episodes' AND status = 'pending')
                """
            ).fetchall()
            for story in [self._hydrate_episode(conn, row) for row in rows]:
                named, _ = self._people_named(story.told_text, people, None)
                missing = [
                    p for p in named
                    if p.person_id not in story.people_ids and (person_ids is None or p.person_id in person_ids)
                ]
                for person in missing:
                    conn.execute(
                        "INSERT OR IGNORE INTO memory_episode_people "
                        "(profile_id, episode_id, person_id, role_in_episode) "
                        "VALUES (active_profile(), ?, ?, 'mentioned')",
                        (story.episode_id, person.person_id),
                    )
                if missing:
                    story = self._hydrate_episode(conn, conn.execute(_SELECT_EPISODE, (story.episode_id,)).fetchone())
                    self._index_episode_row(conn, story)
                    new_links += [(story, person) for person in missing]
        return new_links

    # ------------------------------------------------------------------
    # 4. Ongoing Conversation Threads
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_thread(row: sqlite3.Row) -> ThreadRecord:
        pids = tuple(str(x) for x in _safe_json_list(row["people_ids_json"]) if str(x).strip())
        explained = tuple(str(x) for x in _safe_json_list(row["already_explained_json"]) if str(x).strip())
        return ThreadRecord(
            thread_id=str(row["thread_id"]),
            topic=str(row["topic"]),
            title=str(row["title"]),
            people_ids=pids,
            last_known_context=str(row["last_known_context"]),
            already_explained=explained,
            status=str(row["status"]),
            user_preference_mode=str(row["user_preference_mode"]),
            sensitive_for_greeting=bool(int(row["sensitive_for_greeting"])),
            first_discussed_at=str(row["first_discussed_at"]),
            last_discussed_at=str(row["last_discussed_at"]),
            source_request_id=row["source_request_id"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _index_thread_row(self, conn: sqlite3.Connection, th: ThreadRecord) -> None:
        body = " ".join([th.topic, th.last_known_context, *th.already_explained])
        self._sync_fts(
            conn,
            entity_id=th.thread_id,
            entity_type="thread",
            title=th.title,
            body=body,
            is_searchable=(th.status in ("ongoing", "resolved", "historical")),
        )

    def _is_thread_greeting_sensitive(
        self,
        conn: sqlite3.Connection,
        *,
        topic: str,
        title: str,
        context: str,
        people_ids: Sequence[str],
        explicit_flag: Optional[bool] = None,
    ) -> bool:
        if explicit_flag:
            return True
        if topic.strip().lower() in GREETING_SENSITIVE_TOPICS:
            return True
        combined = f"{topic} {title} {context}"
        if _GREETING_SENSITIVE_TEXT_RE.search(combined):
            return True
        if people_ids:
            placeholders = ",".join("?" for _ in people_ids)
            rows = conn.execute(
                f"SELECT relationship_to_user FROM memory_people "
                f"WHERE profile_id = active_profile() AND person_id IN ({placeholders})",
                list(people_ids),
            ).fetchall()
            for r in rows:
                if str(r["relationship_to_user"]) == "ex_partner":
                    return True
        return False

    def upsert_thread(
        self,
        *,
        topic: str,
        title: str,
        last_known_context: str,
        people_ids: Sequence[str] = (),
        already_explained: Sequence[str] = (),
        user_preference_mode: str = "unspecified",
        sensitive_for_greeting: Optional[bool] = None,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> tuple[ThreadRecord, str]:
        """Create or update an ongoing conversation thread cleanly."""
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        self._mm.require_persistence()
        clean_title = _clean_text(title, max_len=120)
        clean_ctx = _clean_text(last_known_context, max_len=360)
        clean_topic = _clean_text(topic or "general", max_len=60).lower().replace(" ", "_")

        for txt in (clean_title, clean_ctx, *already_explained):
            if txt:
                v = self.policy.contains_sensitive_or_prohibited_content(txt)
                if v is not None:
                    raise MemoryPolicyRejectedError(v[0], v[1])

        pref_mode = (user_preference_mode or "unspecified").strip().lower()
        if pref_mode not in ("listening_only", "seeking_advice", "unspecified"):
            pref_mode = "unspecified"

        clean_pids = list(dict.fromkeys(str(p) for p in people_ids if p))
        clean_explained = [_clean_text(x, max_len=180) for x in already_explained if _clean_text(x, 180)]
        now_iso = _utc_now_iso(now_utc)

        with self._mm._transaction() as conn:
            is_sensitive = self._is_thread_greeting_sensitive(
                conn,
                topic=clean_topic,
                title=clean_title,
                context=clean_ctx,
                people_ids=clean_pids,
                explicit_flag=sensitive_for_greeting,
            )

            existing_rows = conn.execute(
                "SELECT * FROM memory_threads "
                "WHERE profile_id = active_profile() AND status = 'ongoing' ORDER BY last_discussed_at DESC"
            ).fetchall()
            matched: Optional[ThreadRecord] = None
            title_tokens = set(_tokenize_fts(clean_title))
            for r in existing_rows:
                th = self._row_to_thread(r)
                pid_overlap = bool(set(clean_pids) & set(th.people_ids)) if clean_pids and th.people_ids else False
                if th.topic == clean_topic and (pid_overlap or (not clean_pids and not th.people_ids)):
                    matched = th
                    break
                if pid_overlap and len(title_tokens & set(_tokenize_fts(th.title))) >= 1:
                    matched = th
                    break
                if _norm_key(th.title) == _norm_key(clean_title):
                    matched = th
                    break

            if matched is None:
                thread_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO memory_threads (
                        profile_id, thread_id, topic, title, people_ids_json, last_known_context,
                        already_explained_json, status, user_preference_mode,
                        sensitive_for_greeting, first_discussed_at, last_discussed_at,
                        source_request_id, created_at, updated_at
                    )
                    VALUES (active_profile(), ?, ?, ?, ?, ?, ?, 'ongoing', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        clean_topic,
                        clean_title,
                        json.dumps(clean_pids, ensure_ascii=False),
                        clean_ctx,
                        json.dumps(clean_explained[:8], ensure_ascii=False),
                        pref_mode,
                        1 if is_sensitive else 0,
                        now_iso,
                        now_iso,
                        source_request_id,
                        now_iso,
                        now_iso,
                    ),
                )
                row = conn.execute(
                    _SELECT_THREAD, (thread_id,)
                ).fetchone()
                th = self._row_to_thread(row)
                self._index_thread_row(conn, th)
                return th, "saved"

            merged_pids = list(dict.fromkeys([*matched.people_ids, *clean_pids]))
            merged_explained = list(matched.already_explained)
            seen_exp = {_norm_key(x) for x in merged_explained}
            for item in clean_explained:
                if _norm_key(item) not in seen_exp:
                    merged_explained.append(item)
                    seen_exp.add(_norm_key(item))
            merged_explained = merged_explained[-8:]

            new_pref = pref_mode if pref_mode != "unspecified" else matched.user_preference_mode
            new_sensitive = matched.sensitive_for_greeting or is_sensitive

            conn.execute(
                """
                UPDATE memory_threads
                SET title = ?,
                    people_ids_json = ?,
                    last_known_context = ?,
                    already_explained_json = ?,
                    user_preference_mode = ?,
                    sensitive_for_greeting = ?,
                    last_discussed_at = ?,
                    source_request_id = COALESCE(?, source_request_id),
                    updated_at = ?
                WHERE profile_id = active_profile() AND thread_id = ?
                """,
                (
                    clean_title or matched.title,
                    json.dumps(merged_pids, ensure_ascii=False),
                    clean_ctx,
                    json.dumps(merged_explained, ensure_ascii=False),
                    new_pref,
                    1 if new_sensitive else 0,
                    now_iso,
                    source_request_id,
                    now_iso,
                    matched.thread_id,
                ),
            )
            row = conn.execute(
                _SELECT_THREAD, (matched.thread_id,)
            ).fetchone()
            th = self._row_to_thread(row)
            self._index_thread_row(conn, th)
            return th, "updated"

    def mark_thread_resolved(
        self,
        thread_id: str,
        *,
        resolution_note: str = "",
        resolve_linked_episodes: bool = True,
    ) -> ThreadRecord:
        """Mark an ongoing thread resolved and optionally resolve its active linked episodes."""
        now_iso = _utc_now_iso()
        note = _clean_text(resolution_note, max_len=160)
        with self._mm._transaction() as conn:
            row = conn.execute(_SELECT_THREAD, (thread_id,)).fetchone()
            if row is None:
                raise KeyError(f"Thread {thread_id!r} not found.")
            existing = self._row_to_thread(row)
            new_ctx = existing.last_known_context
            if note and note.lower() not in new_ctx.lower():
                new_ctx = _clean_text(f"{new_ctx} [Selesai: {note}]", max_len=360)

            conn.execute(
                """
                UPDATE memory_threads
                SET status = 'resolved', last_known_context = ?, updated_at = ?
                WHERE profile_id = active_profile() AND thread_id = ?
                """,
                (new_ctx, now_iso, thread_id),
            )
            updated = self._row_to_thread(
                conn.execute(_SELECT_THREAD, (thread_id,)).fetchone()
            )
            self._index_thread_row(conn, updated)

            if resolve_linked_episodes:
                if existing.people_ids:
                    placeholders = ",".join("?" for _ in existing.people_ids)
                    ep_rows = conn.execute(
                        f"""
                        SELECT DISTINCT e.episode_id FROM memory_episodes e
                        JOIN memory_episode_people ep ON ep.episode_id = e.episode_id
                        WHERE e.profile_id = active_profile() AND e.status = 'active'
                          AND ep.person_id IN ({placeholders})
                        """,
                        list(existing.people_ids),
                    ).fetchall()
                else:
                    ep_rows = conn.execute(
                        "SELECT episode_id FROM memory_episodes "
                        "WHERE profile_id = active_profile() AND status = 'active' AND topic = ?",
                        (existing.topic,),
                    ).fetchall()
                for er in ep_rows:
                    conn.execute(
                        "UPDATE memory_episodes SET status = 'resolved', unresolved_context = NULL, updated_at = ? "
                        "WHERE profile_id = active_profile() AND episode_id = ?",
                        (now_iso, er["episode_id"]),
                    )
            return updated

    def archive_thread(self, thread_id: str) -> bool:
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "UPDATE memory_threads SET status = 'archived', updated_at = ? "
                "WHERE profile_id = active_profile() AND thread_id = ?",
                (now_iso, thread_id),
            )
            if cur.rowcount:
                self._sync_fts(conn, entity_id=thread_id, entity_type="thread", title="", body="", is_searchable=False)
                return True
            return False

    def delete_thread(self, thread_id: str) -> bool:
        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "UPDATE memory_threads SET status = 'deleted', updated_at = ? "
                "WHERE profile_id = active_profile() AND thread_id = ?",
                (now_iso, thread_id),
            )
            if cur.rowcount:
                self._sync_fts(conn, entity_id=thread_id, entity_type="thread", title="", body="", is_searchable=False)
                return True
            return False

    def retire_stale_threads(
        self,
        *,
        max_age_days: int = 21,
        now_utc: Optional[datetime] = None,
    ) -> int:
        """Retire inactive ongoing threads into searchable ``historical`` status."""
        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        cutoff_iso = (now_dt - timedelta(days=max(1, int(max_age_days)))).isoformat(timespec="microseconds")
        now_iso = now_dt.isoformat(timespec="microseconds")
        with self._mm._transaction() as conn:
            cur = conn.execute(
                """
                UPDATE memory_threads
                SET status = 'historical', updated_at = ?
                WHERE profile_id = active_profile() AND status = 'ongoing' AND last_discussed_at < ?
                """,
                (now_iso, cutoff_iso),
            )
            return cur.rowcount

    def list_threads(
        self,
        *,
        status: str = "ongoing",
        limit: int = 50,
    ) -> list[ThreadRecord]:
        clauses: list[str] = ["profile_id = active_profile()"]
        params: list[Any] = []
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        else:
            clauses.append("status != 'deleted'")
        params.append(max(1, int(limit)))
        with self._mm._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM memory_threads
                WHERE {' AND '.join(clauses)}
                ORDER BY last_discussed_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._row_to_thread(r) for r in rows]

    def list_greeting_safe_threads(self, limit: int = 3) -> list[ThreadRecord]:
        """Return ONLY ongoing non-sensitive threads safe for a warm greeting."""
        ongoing = self.list_threads(status="ongoing", limit=20)
        safe: list[ThreadRecord] = []
        with self._mm._transaction() as conn:
            for th in ongoing:
                if th.sensitive_for_greeting:
                    continue
                if self._is_thread_greeting_sensitive(
                    conn,
                    topic=th.topic,
                    title=th.title,
                    context=th.last_known_context,
                    people_ids=th.people_ids,
                ):
                    continue
                safe.append(th)
                if len(safe) >= max(1, int(limit)):
                    break
        return safe

    # ------------------------------------------------------------------
    # 5. Sensitive Memory & Address Protection (DPAPI Encrypted at Rest)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_sensitive_meta(row: sqlite3.Row) -> SensitiveRecordMeta:
        scheme = str(row["encryption_scheme"])
        return SensitiveRecordMeta(
            record_id=str(row["record_id"]),
            record_type=str(row["record_type"]),
            label=str(row["label"]),
            encryption_scheme=scheme,
            masked_preview=f"[Terenkripsi lokal • {scheme}]",
            explicit_user_request=bool(int(row["explicit_user_request"])),
            source_request_id=row["source_request_id"],
            status=str(row["status"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def save_sensitive_record(
        self,
        *,
        record_type: str,
        label: str,
        plaintext_value: str,
        explicit_user_request: bool,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> SensitiveRecordMeta:
        """Encrypt and save a sensitive personal record (explicit request ONLY).

        - Hard-blocks passwords, API keys, PINs, OTPs, bank/card/NIK secrets.
        - Rejects casual mentions where ``explicit_user_request`` is False.
        - Fails closed with ``SensitiveCryptoUnavailableError`` if OS DPAPI is
          unavailable — NEVER stores sensitive values in plaintext.
        """
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        self._mm.require_persistence()
        rtype = (record_type or "").strip().lower()
        if rtype not in VALID_SENSITIVE_RECORD_TYPES:
            raise MemoryPolicyRejectedError(
                "invalid_sensitive_type",
                f"Jenis informasi sensitif tidak didukung: {record_type!r}.",
            )

        if not explicit_user_request:
            raise MemoryPolicyRejectedError(
                "explicit_request_required",
                "Informasi sensitif seperti alamat hanya disimpan jika diminta secara eksplisit.",
            )

        clean_label = _clean_text(label or rtype, max_len=80)
        clean_value = _clean_text(plaintext_value, max_len=280)
        if len(clean_value) < 4:
            raise MemoryPolicyRejectedError("invalid_sensitive_value", "Nilai informasi terlalu pendek.")

        # NEVER store credentials, API keys, PINs, financial IDs, or clinical diagnoses
        for txt in (clean_label, clean_value):
            violation = self.policy.contains_sensitive_or_prohibited_content(txt)
            if violation is not None:
                raise MemoryPolicyRejectedError(violation[0], violation[1])

        # Fail-closed OS DPAPI encryption (raises SensitiveCryptoUnavailableError if unavailable)
        encrypted_blob, scheme = self._vault.encrypt_text(clean_value)
        now_iso = _utc_now_iso(now_utc)

        with self._mm._transaction() as conn:
            # Update existing active record with same type + label instead of duplicating
            existing = conn.execute(
                """
                SELECT record_id FROM memory_sensitive_records
                WHERE profile_id = active_profile() AND status = 'active' AND record_type = ? AND LOWER(label) = LOWER(?)
                LIMIT 1
                """,
                (rtype, clean_label),
            ).fetchone()

            if existing is not None:
                rec_id = str(existing["record_id"])
                conn.execute(
                    """
                    UPDATE memory_sensitive_records
                    SET encrypted_value = ?,
                        encryption_scheme = ?,
                        explicit_user_request = 1,
                        source_request_id = COALESCE(?, source_request_id),
                        updated_at = ?
                    WHERE profile_id = active_profile() AND record_id = ?
                    """,
                    (encrypted_blob, scheme, source_request_id, now_iso, rec_id),
                )
            else:
                rec_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO memory_sensitive_records (
                        profile_id, record_id, record_type, label, encrypted_value, encryption_scheme,
                        explicit_user_request, source_request_id, status, created_at, updated_at
                    )
                    VALUES (active_profile(), ?, ?, ?, ?, ?, 1, ?, 'active', ?, ?)
                    """,
                    (
                        rec_id,
                        rtype,
                        clean_label,
                        encrypted_blob,
                        scheme,
                        source_request_id,
                        now_iso,
                        now_iso,
                    ),
                )
            row = conn.execute(
                _SELECT_SENSITIVE, (rec_id,)
            ).fetchone()
            return self._row_to_sensitive_meta(row)

    def list_sensitive_records(self, *, include_deleted: bool = False) -> list[SensitiveRecordMeta]:
        """List metadata of encrypted sensitive records (NEVER returns plaintext)."""
        status_sql = "" if include_deleted else "AND status = 'active'"
        with self._mm._transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM memory_sensitive_records WHERE profile_id = active_profile() "
                f"{status_sql} ORDER BY updated_at DESC"
            ).fetchall()
            return [self._row_to_sensitive_meta(r) for r in rows]

    def reveal_sensitive_record(self, record_id: str) -> Optional[str]:
        """Decrypt a single active record to show it, unless the speaker may not read it."""
        if not self._mm.active_speaker.permissions.sensitive_records:
            return None
        return self._decrypt_sensitive_record(record_id)

    def contains_sensitive_value(self, text: str) -> bool:
        """Whether ``text`` would leak a stored value. Holds for every speaker."""
        lowered = text.lower()
        for meta in self.list_sensitive_records(include_deleted=False):
            try:
                value = self._decrypt_sensitive_record(meta.record_id)
            except SensitiveCryptoUnavailableError:
                continue
            if value and value.lower() in lowered:
                return True
        return False

    def _decrypt_sensitive_record(self, record_id: str) -> Optional[str]:
        with self._mm._transaction() as conn:
            row = conn.execute(
                "SELECT encrypted_value, encryption_scheme FROM memory_sensitive_records "
                "WHERE profile_id = active_profile() AND record_id = ? AND status = 'active'",
                (record_id,),
            ).fetchone()
            if row is None:
                return None
            return self._vault.decrypt_text(
                str(row["encrypted_value"]),
                scheme=str(row["encryption_scheme"]),
            )

    def get_active_sensitive_value(self, record_type: str) -> Optional[tuple[str, str]]:
        """Decrypt the most recent active record of ``record_type`` to show it to the speaker.

        None as well when the speaker may not read vault data. See ``SpeakerPermissions``.
        """
        if not self._mm.active_speaker.permissions.sensitive_records:
            return None
        with self._mm._transaction() as conn:
            row = conn.execute(
                """
                SELECT label, encrypted_value, encryption_scheme
                FROM memory_sensitive_records
                WHERE profile_id = active_profile() AND record_type = ? AND status = 'active'
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (record_type.strip().lower(),),
            ).fetchone()
            if row is None:
                return None
            plaintext = self._vault.decrypt_text(
                str(row["encrypted_value"]),
                scheme=str(row["encryption_scheme"]),
            )
            return str(row["label"]), plaintext

    def update_sensitive_record(
        self,
        record_id: str,
        *,
        label: Optional[str] = None,
        plaintext_value: Optional[str] = None,
    ) -> SensitiveRecordMeta:
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM memory_sensitive_records "
                "WHERE profile_id = active_profile() AND record_id = ? AND status = 'active'",
                (record_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Sensitive record {record_id!r} not found.")

            new_label = _clean_text(label, 80) if label is not None else str(row["label"])
            new_blob = str(row["encrypted_value"])
            new_scheme = str(row["encryption_scheme"])

            if plaintext_value is not None:
                clean_val = _clean_text(plaintext_value, 280)
                if len(clean_val) < 4:
                    raise MemoryPolicyRejectedError("invalid_sensitive_value", "Nilai informasi terlalu pendek.")
                v = self.policy.contains_sensitive_or_prohibited_content(clean_val)
                if v is not None:
                    raise MemoryPolicyRejectedError(v[0], v[1])
                new_blob, new_scheme = self._vault.encrypt_text(clean_val)

            conn.execute(
                """
                UPDATE memory_sensitive_records
                SET label = ?, encrypted_value = ?, encryption_scheme = ?, updated_at = ?
                WHERE profile_id = active_profile() AND record_id = ?
                """,
                (new_label, new_blob, new_scheme, now_iso, record_id),
            )
            updated = conn.execute(
                _SELECT_SENSITIVE, (record_id,)
            ).fetchone()
            return self._row_to_sensitive_meta(updated)

    def delete_sensitive_record(self, record_id: str) -> bool:
        """Permanently delete an encrypted sensitive record from local SQLite."""
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM memory_sensitive_records "
                "WHERE profile_id = active_profile() AND record_id = ?",
                (record_id,),
            )
            return cur.rowcount > 0

    def delete_all_sensitive_records(self) -> int:
        """Permanently delete ALL sensitive records separately from normal memories."""
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM memory_sensitive_records WHERE profile_id = active_profile()"
            )
            return cur.rowcount

    def get_private_terms_for_sanitization(self) -> list[str]:
        """Collect local private terms (names, people, sensitive values) for RAG outbound stripping."""
        terms: list[str] = []
        seen: set[str] = set()

        def _add(val: Optional[str]) -> None:
            cleaned = (val or "").strip()
            if len(cleaned) >= 3 and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                terms.append(cleaned)

        # User profile full/preferred names
        _add(self.get_full_name())
        _add(self.get_preferred_addressing_name())
        # Every registered person's name is identity data, whoever is searching
        for profile in self._mm.profiles.list_profiles(include_inactive=True):
            for name in profile.known_names:
                _add(name)

        # People names and aliases
        for p in self.list_people(status="active", limit=100):
            _add(p.canonical_name)
            for a in p.aliases:
                _add(a)

        # Decrypted sensitive values (used ONLY locally for outbound leak prevention)
        for meta in self.list_sensitive_records(include_deleted=False):
            try:
                _add(self._decrypt_sensitive_record(meta.record_id))
            except SensitiveCryptoUnavailableError:
                pass

        return terms

    # ------------------------------------------------------------------
    # 6. Full-text Longitudinal Search (FTS5 + fallback)
    # ------------------------------------------------------------------

    def search_longitudinal(
        self,
        query: str,
        *,
        limit: int = 8,
    ) -> dict[str, list[Any]]:
        """Search across active people, episodes, and ongoing/historical threads."""
        tokens = _tokenize_fts(query)
        result: dict[str, list[Any]] = {"people": [], "episodes": [], "threads": []}
        if not tokens:
            return result

        with self._mm._transaction() as conn:
            matched_ids: dict[str, list[str]] = {"person": [], "episode": [], "thread": []}
            if self._mm.fts5_available:
                fts_expr = " OR ".join(f"{tok}*" for tok in tokens[:8])
                try:
                    rows = conn.execute(
                        """
                        SELECT entity_id, entity_type, bm25(memory_longitudinal_fts) AS rank
                        FROM memory_longitudinal_fts
                        WHERE memory_longitudinal_fts MATCH ? AND entity_id IN (
                            SELECT person_id FROM memory_people WHERE profile_id = active_profile()
                            UNION ALL
                            SELECT episode_id FROM memory_episodes WHERE profile_id = active_profile()
                            UNION ALL
                            SELECT thread_id FROM memory_threads WHERE profile_id = active_profile())
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (fts_expr, max(6, int(limit) * 3)),
                    ).fetchall()
                    for r in rows:
                        et = str(r["entity_type"])
                        eid = str(r["entity_id"])
                        if et in matched_ids and eid not in matched_ids[et]:
                            matched_ids[et].append(eid)
                except sqlite3.Error:
                    pass

            # Hydrate FTS hits
            for pid in matched_ids["person"][:limit]:
                r = conn.execute(
                    "SELECT * FROM memory_people "
                    "WHERE profile_id = active_profile() AND person_id = ? AND status = 'active'", (pid,)
                ).fetchone()
                if r is not None:
                    result["people"].append(self._row_to_person(r))

            for eid in matched_ids["episode"][:limit]:
                r = conn.execute(
                    "SELECT * FROM memory_episodes "
                    "WHERE profile_id = active_profile() AND episode_id = ? AND status IN ('active', 'resolved')",
                    (eid,),
                ).fetchone()
                if r is not None:
                    result["episodes"].append(self._hydrate_episode(conn, r))

            for tid in matched_ids["thread"][:limit]:
                r = conn.execute(
                    "SELECT * FROM memory_threads "
                    "WHERE profile_id = active_profile() AND thread_id = ? AND status IN ('ongoing', 'resolved', 'historical')",
                    (tid,),
                ).fetchone()
                if r is not None:
                    result["threads"].append(self._row_to_thread(r))

        # Rust-accelerated batch lexical scoring fallback when FTS5 misses morphological matches
        if not result["episodes"] or not result["threads"]:
            try:
                from core.rust_memory_backend import get_memory_scoring_backend

                scorer = get_memory_scoring_backend()
                if not result["episodes"]:
                    active_eps = self.list_episodes(status="non_deleted", limit=max(20, limit * 4))
                    if active_eps:
                        ep_scores = scorer.score_candidates_batch(
                            tokens[:8],
                            [],
                            [ep.topic for ep in active_eps],
                            [f"{ep.topic} {' '.join(ep.people_names)}" for ep in active_eps],
                            [
                                f"{ep.summary} {ep.user_stated_feelings or ''} {ep.unresolved_context or ''}"
                                for ep in active_eps
                            ],
                            [-1.0] * len(active_eps),
                        )
                        scored_eps = sorted(
                            (
                                (score, ep)
                                for ep, score in zip(active_eps, ep_scores)
                                if score >= 0.25
                            ),
                            key=lambda pair: (pair[0], pair[1].updated_at),
                            reverse=True,
                        )
                        for _sc, ep in scored_eps[:limit]:
                            if ep not in result["episodes"]:
                                result["episodes"].append(ep)

                if not result["threads"]:
                    all_threads = self.list_threads(status="all", limit=max(20, limit * 4))
                    if all_threads:
                        th_scores = scorer.score_candidates_batch(
                            tokens[:8],
                            [],
                            [th.topic for th in all_threads],
                            [th.title for th in all_threads],
                            [
                                f"{th.last_known_context} {' '.join(th.already_explained)}"
                                for th in all_threads
                            ],
                            [-1.0] * len(all_threads),
                        )
                        scored_ths = sorted(
                            (
                                (score, th)
                                for th, score in zip(all_threads, th_scores)
                                if score >= 0.25
                            ),
                            key=lambda pair: (pair[0], pair[1].last_discussed_at),
                            reverse=True,
                        )
                        for _sc, th in scored_ths[:limit]:
                            if th not in result["threads"]:
                                result["threads"].append(th)
            except Exception as exc:
                logger.debug("Longitudinal Rust lexical fallback skipped safely: %s", exc)

        # Final substring fallback if both FTS5 and lexical scorer returned nothing
        if not result["people"] and not result["episodes"] and not result["threads"]:
            for tok in tokens[:4]:
                if len(tok) < 3:
                    continue
                for p in self.list_people(status="active", search_query=tok, limit=limit):
                    if p not in result["people"]:
                        result["people"].append(p)
                for ep in self.list_episodes(status="non_deleted", search_query=tok, limit=limit):
                    if ep not in result["episodes"]:
                        result["episodes"].append(ep)

        result["people"] = result["people"][:limit]
        result["episodes"] = result["episodes"][:limit]
        result["threads"] = result["threads"][:limit]
        return result
