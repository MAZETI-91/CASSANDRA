"""People CASSANDRA knows about, whether or not they ever talked to it (M5.6, M5.6.2).

Four kinds of people share one list:

- the device owner,
- people who talked to CASSANDRA and agreed to be remembered (they have a memory space),
- people who introduced themself without agreeing (a name and a log of visits),
- people the owner only told CASSANDRA about (nothing they can open).

Being mentioned never creates a speaker, and sharing a name never makes two entries one
person. A visitor is connected to somebody from the owner's stories only after one of the
two said so (``LinkEvidence``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Sequence

from continual_learning.memory.longitudinal_memory import PersonRecord
from continual_learning.memory.name_provenance import InfoSource, NameLedger
from continual_learning.social_memory import UNSPECIFIED_RELATIONSHIPS, RelationshipStatus, SocialMemory
from continual_learning.user_profiles import (
    GUEST_PROFILE_ID,
    ActiveSpeaker,
    ConsentState,
    LinkEvidence,
    ProfileError,
    SpeakerRole,
    UserProfile,
    name_tokens,
)
from core.identity_signals import EVIDENCE_CONFIDENCE, IdentityEvidence, IdentityState
from core.person_names import NameKind


class PersonKind(str, Enum):
    """How well somebody is known. What they are to the owner is a separate matter."""

    DEVICE_OWNER = "device_owner"
    KNOWN_PERSON = "known_person"  # the owner told about them, or confirmed who they are
    GUEST = "guest"  # talked to CASSANDRA; the owner has not confirmed who they are
    UNKNOWN_PERSON = "unknown_person"  # talked without giving a name


@dataclass(frozen=True)
class Person:
    name: str
    aliases: tuple[str, ...] = ()
    relationship: Optional[str] = None  # to the owner, as the owner described it
    profile: Optional[UserProfile] = None
    known_person_id: Optional[str] = None

    @property
    def key(self) -> str:
        return self.profile.profile_id if self.profile else f"known:{self.known_person_id}"

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)

    @property
    def is_owner(self) -> bool:
        return self.profile is not None and self.profile.is_owner

    @property
    def kind(self) -> PersonKind:
        if self.is_owner:
            return PersonKind.DEVICE_OWNER
        if self.profile is None or self.profile.link_evidence == LinkEvidence.OWNER.value:
            return PersonKind.KNOWN_PERSON
        return PersonKind.GUEST

    @property
    def has_space(self) -> bool:
        return (
            self.profile is not None and self.profile.is_active and self.profile.has_memory_space
        )


@dataclass(frozen=True)
class PersonAttributes:
    """Who somebody is and what they are called, with whose word each part is.

    ``owner_given_nickname`` is what the owner calls them. It does not say that they chose
    the name or know about it; ``name_chosen_by_themself`` would, and only they can give that.
    ``preferred_name_for_owner`` is the name to use when talking about them with the owner.
    """

    canonical_name: str
    aliases: tuple[str, ...]  # what people in general call them
    owner_given_nickname: Optional[str]
    preferred_name_for_owner: Optional[str]
    name_chosen_by_themself: Optional[str]
    relationship_type: Optional[str]  # None while nothing was said about it
    relationship_target: str
    verification_status: RelationshipStatus
    relationship_source: Optional[InfoSource]
    nickname_source: Optional[InfoSource]
    name_source: Optional[InfoSource]
    alias_sources: tuple[InfoSource, ...]  # in the order of ``aliases``


@dataclass(frozen=True)
class Recognition:
    """Who a claimed name may be. A shared name alone never settles it for ``contacts``."""

    certain: tuple[Person, ...] = ()  # the name fits people who talked here before
    maybe: tuple[Person, ...] = ()  # they used a shorter name until now
    contacts: tuple[Person, ...] = ()  # people the owner told about


class PersonRegistry:
    """One view over memory spaces and the owner's own list of people."""

    def __init__(self, memory_manager: Any) -> None:
        self._manager = memory_manager
        self._profiles = memory_manager.profiles
        self._social = SocialMemory(memory_manager)

    @property
    def profiles(self) -> Any:
        return self._profiles

    def people(self) -> list[Person]:
        """Owner first, then people who talked here, then people who were only mentioned."""
        contacts = {c.person_id: c for c in self._owner_contacts()}
        own_names = self._profiles.stated_names()
        listed: list[Person] = []
        for profile in (
            *self._profiles.list_profiles(include_inactive=True), *self._profiles.list_visitors()
        ):
            contact = contacts.pop(profile.known_person_id or "", None)
            names = [*profile.known_names, *own_names.get(profile.profile_id, ())]
            if contact is not None:
                names += contact.all_names
            listed.append(
                Person(
                    name=profile.display_name,
                    aliases=_others(profile.display_name, names),
                    relationship=contact.relationship_to_user if contact else None,
                    profile=profile,
                    known_person_id=contact.person_id if contact else None,
                )
            )
        owner_tokens = name_tokens(*listed[0].names)
        for contact in contacts.values():
            if name_tokens(contact.canonical_name) & owner_tokens:
                continue
            name = contact.effective_reference
            listed.append(
                Person(
                    name=name,
                    aliases=_others(name, contact.all_names),
                    relationship=contact.relationship_to_user,
                    known_person_id=contact.person_id,
                )
            )
        return listed

    def attributes(self, contact: PersonRecord) -> PersonAttributes:
        """Everything on record about who ``contact`` is, a person from the active user's list."""
        names = contact.names
        is_owner = self._manager.active_profile.is_owner
        status, source = RelationshipStatus.UNKNOWN, None
        relationship = contact.relationship_to_user
        if relationship in UNSPECIFIED_RELATIONSHIPS:
            relationship = None
        elif is_owner:
            status, record = self._social.about_contact(contact.person_id)
            source = InfoSource.OWNER_STATEMENT
            if record is not None and record.source == "person":
                source = InfoSource.SELF_INTRODUCTION
            elif status not in (RelationshipStatus.OWNER_CONFIRMED, RelationshipStatus.OWNER_CORRECTED):
                source = InfoSource.SPEAKER_STATEMENT
        else:
            source = InfoSource.SPEAKER_STATEMENT
        nickname = names.ledger.owner_nickname(names.nickname)
        return PersonAttributes(
            canonical_name=contact.canonical_name,
            aliases=contact.common_aliases,
            owner_given_nickname=names.nickname,
            preferred_name_for_owner=contact.preferred_reference,
            name_chosen_by_themself=names.chosen,
            relationship_type=relationship.upper() if relationship else None,
            relationship_target="DEVICE_OWNER" if is_owner else "SPEAKER",
            verification_status=status,
            relationship_source=source,
            nickname_source=nickname.source if nickname else None,
            name_source=_source_of_name(names.ledger, contact.canonical_name),
            alias_sources=tuple(
                _source_of_name(names.ledger, alias) or InfoSource.UNKNOWN for alias in contact.common_aliases
            ),
        )

    def find(self, name: str, people: Optional[Sequence[Person]] = None) -> list[Person]:
        """People answering to ``name``. More than one means the name is ambiguous.

        Pass ``people`` to look up several names without reading the list again.
        """
        wanted = name_tokens(name)
        if not wanted:
            return []
        if people is None:
            people = self.people()
        exact = [p for p in people if any(name_tokens(n) == wanted for n in p.names)]
        return exact or [p for p in people if wanted & name_tokens(*p.names)]

    def recognize(
        self, name: str, people: Optional[Sequence[Person]] = None, *, exact: bool = False
    ) -> Recognition:
        """Compare a claimed name with everybody. ``exact`` is for an answer to a choice.

        "Cinta" may be the Cinta Dina Puspita who was here before. "Cinta Laura" may not.
        """
        wanted = name_tokens(name)
        if not wanted:
            return Recognition()
        same: list[Person] = []
        partly: list[Person] = []
        maybe: list[Person] = []
        contacts: list[Person] = []
        for person in self.people() if people is None else people:
            known = [name_tokens(n) for n in person.names]
            is_same = any(n == wanted for n in known)
            is_part = any(wanted < n for n in known)
            extends = any(n < wanted for n in known) and not any(
                len(n) > 1 and not n <= wanted for n in known
            )
            if not (is_same or is_part or extends):
                continue
            if person.profile is None:
                contacts.append(person)
            else:
                (same if is_same else partly if is_part else maybe).append(person)
        full = len(wanted) > 1
        certain = same if same and (exact or full) else same + partly
        return Recognition(tuple(certain), tuple(maybe), tuple(contacts))

    def owner(self) -> Person:
        return self.people()[0]

    def speaker_for(self, person: Person, evidence: IdentityEvidence) -> ActiveSpeaker:
        """Speaker identity for a recognised person. Switched off means not even a visit log."""
        if person.profile is not None and person.profile.is_active:
            return ActiveSpeaker.of(person.profile, evidence)
        return self.unstored_speaker(person.name, evidence)

    @staticmethod
    def unstored_speaker(
        name: str, evidence: IdentityEvidence, state: IdentityState = IdentityState.IDENTIFIED
    ) -> ActiveSpeaker:
        """Somebody with a name who is not, or not yet, a person of their own in the list."""
        return ActiveSpeaker(
            profile_id=GUEST_PROFILE_ID,
            role=SpeakerRole.PERSON,
            name=name,
            state=state,
            evidence=evidence,
            confidence=EVIDENCE_CONFIDENCE[evidence],
        )

    def may_ask_to_remember(self, speaker: ActiveSpeaker) -> bool:
        """False for people who answered before, also when the owner switched them off."""
        if speaker.role is not SpeakerRole.PERSON or not speaker.has_record:
            return False
        profile = self._profiles.get(speaker.profile_id)
        return profile.consent_state == ConsentState.NOT_ASKED.value and profile.memory_enabled

    def register(self, speaker: ActiveSpeaker) -> ActiveSpeaker:
        """Give a memory space to a speaker who just agreed to be remembered."""
        if speaker.has_record:
            profile = self._profiles.get(speaker.profile_id)
        elif speaker.name:
            profile = self._profiles.introduce(
                speaker.name, evidence=speaker.evidence, confidence=speaker.confidence
            )
        else:
            raise ProfileError("Nama pembicara belum diketahui.")
        return ActiveSpeaker.of(
            self._profiles.set_consent(profile.profile_id, agreed=True), speaker.evidence
        )

    # ------------------------------------------------------------------

    def _owner_contacts(self) -> list[Any]:
        with self._manager.profile_context.bound(self._profiles.get_owner().profile_id):
            return self._manager.longitudinal.list_people(status="active", limit=200)


def _source_of_name(ledger: NameLedger, name: str) -> Optional[InfoSource]:
    """Whose word a name is, leaving out what only the user calls the person."""
    facts = ledger.facts(name)
    ordered = (NameKind.COMMON, NameKind.FULL, NameKind.INTRODUCED, NameKind.CHOSEN, None, NameKind.NICKNAME)
    return next((facts[kind].source for kind in ordered if kind in facts), None)


def _others(name: str, names: Any) -> tuple[str, ...]:
    seen = {name.lower()}
    kept: list[str] = []
    for other in names:
        if other and other.lower() not in seen:
            seen.add(other.lower())
            kept.append(other)
    return tuple(kept)
