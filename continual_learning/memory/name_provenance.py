"""What kind of name each stored name of a person is, and whose word it is (M5.6.2).

Kept in ``memory_people.alias_provenance_json``. One name can be several things: "Cici" may
be the name she introduced herself with and also what the owner calls her, and each of
the two has its own source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from core.person_names import NameKind, is_part_of_name


class InfoSource(str, Enum):
    OWNER_STATEMENT = "OWNER_STATEMENT"
    OWNER_EDIT = "OWNER_EDIT"  # typed in the memory window
    SELF_INTRODUCTION = "SELF_INTRODUCTION"
    SPEAKER_STATEMENT = "SPEAKER_STATEMENT"  # a visitor, or an owner known only by a typed name
    MERGED_PROFILE = "MERGED_PROFILE"
    RECONCILED_MEMORY = "RECONCILED_MEMORY"  # reconciled from historical thread/episode without direct owner proof
    UNKNOWN = "UNKNOWN"  # stored before sources were kept

    @property
    def is_owner(self) -> bool:
        return self in (InfoSource.OWNER_STATEMENT, InfoSource.OWNER_EDIT)


# Values written before M5.6.2, and the labels callers pass for an action
_SOURCE_OF_LABEL = {
    "explicit_user_statement": InfoSource.OWNER_STATEMENT,
    "explicit_user_alias": InfoSource.OWNER_STATEMENT,
    "explicit_user_alias_correction": InfoSource.OWNER_STATEMENT,
    "explicit_user_preference": InfoSource.OWNER_STATEMENT,
    "user_correction": InfoSource.OWNER_STATEMENT,
    "introduced_themself": InfoSource.SELF_INTRODUCTION,
    "merged_from_person": InfoSource.MERGED_PROFILE,
    "historical_reconciliation": InfoSource.RECONCILED_MEMORY,
    "reconciled_memory": InfoSource.RECONCILED_MEMORY,
    "user_manual_edit": InfoSource.OWNER_EDIT,
    "user_manual_ui": InfoSource.OWNER_EDIT,
}


def info_source(label: Optional[str]) -> InfoSource:
    try:
        return InfoSource(label)
    except ValueError:
        return _SOURCE_OF_LABEL.get(label or "", InfoSource.UNKNOWN)


@dataclass(frozen=True)
class StatedNames:
    """Names that one message gives to somebody. The first nickname is the usual one."""

    full: Optional[str] = None
    common: tuple[str, ...] = ()
    nicknames: tuple[str, ...] = ()
    extra_nicknames: tuple[str, ...] = ()  # "kadang aku manggil dia Cicil juga"
    chosen: Optional[str] = None  # only from the person themself

    def __iter__(self) -> Iterator[str]:
        for name in (self.full, self.chosen, *self.common, *self.nicknames, *self.extra_nicknames):
            if name:
                yield name

    def __bool__(self) -> bool:
        return any(True for _ in self)


@dataclass(frozen=True)
class NameFact:
    """``kind`` is None for a name stored before kinds were recorded.

    ``replaced`` holds the columns this name took over with their old values, so that the
    statement can be taken back.
    """

    kind: Optional[NameKind]
    source: InfoSource
    source_request_id: Optional[str] = None
    added_at: Optional[str] = None
    replaced: Optional[Mapping[str, Optional[str]]] = None


def name_key(name: Optional[str]) -> str:
    return " ".join((name or "").split()).lower()


class NameLedger:
    """The provenance of all names of one person."""

    _UNSPECIFIED = "unspecified"

    def __init__(self, raw: Optional[Mapping[str, Any]] = None) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self._labels: dict[str, str] = {}
        for name, entry in (raw or {}).items():
            if not isinstance(entry, Mapping):
                continue
            kinds = entry.get("kinds")
            if not isinstance(kinds, Mapping):
                kinds = {self._UNSPECIFIED: entry}
            self._entries[name_key(name)] = {str(k): dict(v) for k, v in kinds.items() if isinstance(v, Mapping)}
            self._labels[name_key(name)] = name

    def facts(self, name: Optional[str]) -> dict[Optional[NameKind], NameFact]:
        found: dict[Optional[NameKind], NameFact] = {}
        for label, fact in self._entries.get(name_key(name), {}).items():
            try:
                kind = None if label == self._UNSPECIFIED else NameKind(label)
            except ValueError:
                kind = None
            found[kind] = NameFact(
                kind, info_source(fact.get("source")), fact.get("source_request_id"), fact.get("added_at"),
                fact.get("replaced"),
            )
        return found

    def owner_nickname(self, name: Optional[str]) -> Optional[NameFact]:
        """Why ``name`` counts as what the user of this memory calls the person, or None."""
        facts = self.facts(name)
        if NameKind.NICKNAME in facts:
            return facts[NameKind.NICKNAME]
        old = facts.get(None)
        return old if old is not None and old.source.is_owner else None

    def record(
        self,
        name: str,
        kind: NameKind,
        source: InfoSource,
        *,
        source_request_id: Optional[str],
        at: str,
        replaced: Optional[Mapping[str, Optional[str]]] = None,
    ) -> bool:
        """Remember a fact about a name. Saying the same again changes nothing.

        The owner's word takes the place of somebody else's, never the other way around.
        """
        known = self.facts(name).get(kind)
        if known is not None and replaced is None and (known.source.is_owner or not source.is_owner):
            return False
        fact: dict[str, Any] = {
            "source": source.value, "source_request_id": source_request_id, "added_at": at,
        }
        if replaced is not None:
            fact["replaced"] = dict(replaced)
        self._entries.setdefault(name_key(name), {})[kind.value] = fact
        self._labels.setdefault(name_key(name), name)
        return True

    def note_known(self, name: str, source: InfoSource = InfoSource.UNKNOWN) -> None:
        """Mark a name that came without any provenance."""
        if not self._entries.get(name_key(name)):
            self._entries[name_key(name)] = {self._UNSPECIFIED: {"source": source.value}}
            self._labels.setdefault(name_key(name), name)

    def adopt(self, name: str, other: "NameLedger") -> None:
        """Take over what another profile knew about a name it brings along."""
        mine = self._entries.setdefault(name_key(name), {})
        for label, fact in other._entries.get(name_key(name), {}).items():
            mine.setdefault(label, dict(fact))
        self._labels.setdefault(name_key(name), name)

    def forget(
        self, name: str, *, request_id: Optional[str] = None, keep: Optional[NameKind] = None
    ) -> None:
        """Drop everything about a name, or only what one message said about it."""
        entry = self._entries.get(name_key(name), {})
        kept = {
            label: fact
            for label, fact in entry.items()
            if (request_id is not None and fact.get("source_request_id") != request_id)
            or (keep is not None and label == keep.value)
        }
        if kept:
            self._entries[name_key(name)] = kept
        else:
            self._entries.pop(name_key(name), None)
            self._labels.pop(name_key(name), None)

    def keep_only(self, names: Iterable[Optional[str]]) -> None:
        wanted = {name_key(n) for n in names if n}
        for key in [k for k in self._entries if k not in wanted]:
            self._entries.pop(key)
            self._labels.pop(key, None)

    def told_by(self, request_id: str) -> list[tuple[str, Optional[NameKind], NameFact]]:
        """Every fact that one message added."""
        return [
            (label, kind, fact)
            for label in list(self._labels.values())
            for kind, fact in self.facts(label).items()
            if fact.source_request_id == request_id
        ]

    def as_dict(self) -> dict[str, Any]:
        return {self._labels[key]: {"kinds": kinds} for key, kinds in self._entries.items() if kinds}

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False)


@dataclass
class PersonNames:
    """The names of one person while something said about them is worked in.

    Nothing already known gets lost: a name that gives way to another stays as an alias.
    """

    canonical: str
    others: list[str]  # every name but the canonical one
    preferred: Optional[str]  # what to call the person when talking with this user
    ledger: NameLedger

    @property
    def nickname(self) -> Optional[str]:
        """What the user of this memory calls them; None while that is only a common name."""
        return self.preferred if self.ledger.owner_nickname(self.preferred) else None

    @property
    def chosen(self) -> Optional[str]:
        """How the person asked to be called, in their own words."""
        return next((n for n in (self.canonical, *self.others) if NameKind.CHOSEN in self.ledger.facts(n)), None)

    @property
    def common_aliases(self) -> list[str]:
        """The other names without the user's own nickname, unless others use that as well."""
        own = name_key(self.nickname)
        shared = NameKind.COMMON in self.ledger.facts(self.nickname)
        return [n for n in self.others if shared or name_key(n) != own]

    def knows(self, name: str) -> bool:
        return name_key(name) in {name_key(n) for n in (self.canonical, *self.others)}

    def introduce(self, name: str, source: InfoSource, *, source_request_id: Optional[str], at: str) -> None:
        """The person was mentioned as ``name``, which may be a new or a fuller one."""
        if self.knows(name):
            if not self.ledger.facts(name):
                self.ledger.note_known(name)
            return
        fact = {"source_request_id": source_request_id, "at": at}
        if is_part_of_name(self.canonical, name):
            self._rename(name, NameKind.INTRODUCED, source, **fact)
            return
        self.others.append(name)
        self.ledger.record(name, NameKind.INTRODUCED, source, **fact, replaced=self._as_first_choice(name))

    def state(
        self, stated: StatedNames, source: InfoSource, *, source_request_id: Optional[str], at: str
    ) -> None:
        """Work in what a message says about the names."""
        fact = {"source_request_id": source_request_id, "at": at}
        if stated.full and not is_part_of_name(stated.full, self.canonical):
            if name_key(stated.full) == name_key(self.canonical):
                self._mark(stated.full)
                self.ledger.record(stated.full, NameKind.FULL, source, **fact)
            else:
                self._rename(stated.full, NameKind.FULL, source, **fact)
        if stated.chosen:
            self._mark(stated.chosen)
            self._keep(stated.chosen)
            replaced = None
            if self.nickname is None and name_key(stated.chosen) != name_key(self.preferred):
                replaced = {"preferred_reference": self.preferred}
                self.preferred = stated.chosen
            self.ledger.record(stated.chosen, NameKind.CHOSEN, source, **fact, replaced=replaced)
        for name in stated.common:
            self._mark(name)
            self._keep(name)
            self.ledger.record(name, NameKind.COMMON, source, **fact, replaced=self._as_first_choice(name))
        for position, name in enumerate((*stated.nicknames, *stated.extra_nicknames)):
            self._mark(name)
            current = self.ledger.owner_nickname(self.preferred)
            # A second nickname does not push the first aside, nor does anybody's word the owner's
            replaces = name_key(name) != name_key(self.preferred) and (
                current is None
                or (position == 0 and bool(stated.nicknames) and (source.is_owner or not current.source.is_owner))
            )
            self._keep(name)
            replaced = {"preferred_reference": self.preferred} if replaces else None
            if replaces:
                self._keep(self.preferred)
                self.preferred = name
            self.ledger.record(name, NameKind.NICKNAME, source, **fact, replaced=replaced)

    def edit(
        self,
        source: InfoSource,
        *,
        canonical: Optional[str] = None,
        others: Optional[Sequence[str]] = None,
        preferred: Optional[str] = None,
        clear_preferred: bool = False,
        source_request_id: Optional[str] = None,
        at: str,
    ) -> None:
        """Set names directly, as the memory window does.

        ``others`` is the complete list of other names. The user's own nickname may be
        missing from it, because it has a field of its own.
        """
        fact = {"source_request_id": source_request_id, "at": at}
        if canonical:
            if name_key(canonical) != name_key(self.canonical):
                self.ledger.record(canonical, NameKind.FULL, source, **fact)
            self.canonical = canonical
        listed = None if others is None else {name_key(n) for n in others}
        if listed is not None:
            known = {name_key(n) for n in self.others}
            for name in self.others:
                if name_key(name) not in listed:
                    self.ledger.forget(name, keep=NameKind.NICKNAME)
            self.others = list(others or ())
            for name in self.others:
                if name_key(name) not in known:
                    self.ledger.record(name, NameKind.COMMON, source, **fact)
        if clear_preferred:
            self.preferred = None
        elif preferred:
            if name_key(preferred) != name_key(self.preferred):
                before = {"preferred_reference": self.preferred}
                self.ledger.record(preferred, NameKind.NICKNAME, source, **fact, replaced=before)
            self.preferred = preferred
        if listed is not None and self.preferred and self.nickname is None:
            if name_key(self.preferred) not in listed | {name_key(self.canonical)}:
                # No longer a name that everybody uses, but still the one to use here
                self.ledger.record(self.preferred, NameKind.NICKNAME, source, **fact)

    def absorb(self, other: "PersonNames") -> list[str]:
        """Take over the names of a second profile of this person. Returns the new ones."""
        added: list[str] = []
        for name in (other.canonical, *other.others):
            if not self.knows(name):
                self.others.append(name)
                added.append(name)
            self.ledger.adopt(name, other.ledger)
            if name in added and not self.ledger.facts(name):
                self.ledger.note_known(name, InfoSource.MERGED_PROFILE)
        if self.nickname is None and (other.nickname or not self.preferred):
            self.preferred = other.nickname or other.preferred
        return added

    def give_back(self, names: Iterable[str]) -> None:
        """Remove names that came from another profile."""
        gone = {name_key(n) for n in names}
        self.others = [n for n in self.others if name_key(n) not in gone]
        for name in gone:
            self.ledger.forget(name)

    def replace_alias(
        self,
        wrong: str,
        right: str,
        source: InfoSource,
        *,
        source_request_id: Optional[str],
        at: str,
    ) -> None:
        """Replace an incorrect alias/nickname atomically while keeping rollback info."""
        wrong_k = name_key(wrong)
        wrong_label = next((n for n in self.others if name_key(n) == wrong_k), None)
        if wrong_label is None and self.preferred and name_key(self.preferred) == wrong_k:
            wrong_label = self.preferred
        removed_kinds = (
            {k: dict(v) for k, v in self.ledger._entries.get(wrong_k, {}).items()}
            if wrong_label is not None
            else {}
        )
        old_preferred = self.preferred
        if wrong_label is not None:
            self.others = [n for n in self.others if name_key(n) != wrong_k]
            self.ledger.forget(wrong_label)
            if self.preferred and name_key(self.preferred) == wrong_k:
                self.preferred = None
        self._keep(right)
        self.preferred = right
        replaced: dict[str, Any] = {"preferred_reference": old_preferred}
        if wrong_label is not None:
            replaced["removed_alias"] = wrong_label
            if removed_kinds:
                replaced["removed_alias_kinds"] = removed_kinds
        self.ledger.record(
            right, NameKind.NICKNAME, source, source_request_id=source_request_id, at=at, replaced=replaced
        )

    def take_back(self, request_id: str) -> bool:
        """Undo what one message said about the names."""
        facts = self.ledger.told_by(request_id)
        if not facts:
            return False
        for _ in facts:  # a name may have replaced one that came with the same message
            for name, _, fact in facts:
                before = dict(fact.replaced or {})
                if "canonical_name" in before and name_key(self.canonical) == name_key(name):
                    old = str(before["canonical_name"])
                    self.others = [n for n in self.others if name_key(n) != name_key(old)] + [self.canonical]
                    self.canonical = old
                if "preferred_reference" in before:
                    took_it = name if "canonical_name" not in before else str(before["canonical_name"])
                    if self.preferred and name_key(self.preferred) == name_key(took_it):
                        self.preferred = before["preferred_reference"]
                if "removed_alias" in before:
                    restored = str(before["removed_alias"])
                    if restored and not self.knows(restored):
                        self.others.append(restored)
                    restored_kinds = before.get("removed_alias_kinds")
                    if restored and isinstance(restored_kinds, Mapping):
                        rk = name_key(restored)
                        self.ledger._entries[rk] = {
                            str(k): dict(v) for k, v in restored_kinds.items() if isinstance(v, Mapping)
                        }
                        self.ledger._labels[rk] = restored
        for name, _, _ in facts:
            self.ledger.forget(name, request_id=request_id)
            if not self.ledger.facts(name) and name_key(name) not in (name_key(self.canonical), name_key(self.preferred)):
                self.others = [n for n in self.others if name_key(n) != name_key(name)]
        return True

    def tidy(self) -> None:
        """Drop provenance of names that are gone."""
        seen: set[str] = {name_key(self.canonical)}
        kept: list[str] = []
        for name in self.others:
            if name and name_key(name) not in seen:
                seen.add(name_key(name))
                kept.append(name)
        self.others = kept
        self._keep(self.preferred)
        self.ledger.keep_only((self.canonical, *self.others))

    def _mark(self, name: str) -> None:
        if self.knows(name) and not self.ledger.facts(name):
            self.ledger.note_known(name)

    def _keep(self, name: Optional[str]) -> None:
        if name and not self.knows(name):
            self.others.append(name)

    def _as_first_choice(self, name: str) -> Optional[dict[str, Optional[str]]]:
        """Use ``name`` to talk about the person while nothing better is known."""
        if self.preferred or name_key(name) == name_key(self.canonical):
            return None
        self.preferred = name
        return {"preferred_reference": None}

    def _rename(
        self, name: str, kind: NameKind, source: InfoSource, *, source_request_id: Optional[str], at: str
    ) -> None:
        """A fuller name becomes the main one, and the old main name stays as an alias."""
        old = self.canonical
        replaced: dict[str, Optional[str]] = {"canonical_name": old}
        self._mark(old)
        self.canonical = name
        self.others = [old, *(n for n in self.others if name_key(n) not in (name_key(name), name_key(old)))]
        if not self.preferred:
            self.preferred, replaced["preferred_reference"] = old, None
        self.ledger.record(
            name, kind, source, source_request_id=source_request_id, at=at, replaced=replaced
        )
