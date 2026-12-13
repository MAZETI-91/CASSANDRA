"""Facts about one person as they are stored, each with whose word it is (M5.6.2).

Kept in ``memory_people.relevant_context_json``. Who somebody is and what they are called has
columns of its own, and what happened is an episode.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from continual_learning.memory.name_provenance import InfoSource, info_source
from core.person_facts import SINGLETON_PERSON_FACT_KEYS, canonical_person_fact, topic_of

MAX_FACTS = 40
MAX_FACT_HISTORY = 20


@dataclass(frozen=True)
class PersonFact:
    """``topic`` is empty for a free note. ``source`` is UNKNOWN for notes from before sources were kept.

    ``fact_key`` and ``fact_value`` hold the canonical structured attribute (e.g.
    ``education.institution`` = ``UNNES``, ``education.major`` = ``Kesehatan Masyarakat``).
    ``replaced`` holds the earlier fact on the same topic so ``take_back`` can undo a turn.
    ``history`` preserves the immutable archive of earlier values whenever a fact is updated.
    """

    text: str
    topic: str = ""
    source: InfoSource = InfoSource.UNKNOWN
    source_request_id: Optional[str] = None
    told_at: Optional[str] = None
    replaced: Optional[Mapping[str, Any]] = None
    fact_key: str = ""
    fact_value: str = ""
    confidence: float = 0.85
    status: str = "active"
    history: tuple[Mapping[str, Any], ...] = ()
    reconciled_from: Optional[Mapping[str, Any]] = None

    @classmethod
    def of(cls, stored: Any) -> Optional["PersonFact"]:
        if isinstance(stored, cls):
            return stored
        if isinstance(stored, str):
            text = stored.strip()
            if not text:
                return None
            topic = topic_of(text)
            fk, fv = canonical_person_fact(topic, text) if topic else ("", text)
            return cls(text=text, topic=topic, fact_key=fk, fact_value=fv)
        if not isinstance(stored, Mapping) or not str(stored.get("text") or "").strip():
            return None
        text = str(stored["text"]).strip()
        topic = str(stored.get("topic") or "")
        derived_key, derived_val = canonical_person_fact(topic, text) if topic else ("", text)
        fact_key = str(stored.get("fact_key") or "").strip() or derived_key
        fact_value = str(stored.get("fact_value") or "").strip() or derived_val
        src = info_source(stored.get("source"))
        raw_conf = stored.get("confidence")
        try:
            confidence = float(raw_conf) if raw_conf is not None else (0.90 if src.is_owner else 0.85)
        except (TypeError, ValueError):
            confidence = 0.85
        status = str(stored.get("status") or "active").strip() or "active"
        raw_hist = stored.get("history")
        history = tuple(dict(h) for h in raw_hist if isinstance(h, Mapping)) if isinstance(raw_hist, list) else ()
        raw_rec = stored.get("reconciled_from")
        reconciled_from = dict(raw_rec) if isinstance(raw_rec, Mapping) else None
        return cls(
            text=text,
            topic=topic,
            source=src,
            source_request_id=stored.get("source_request_id"),
            told_at=stored.get("told_at"),
            replaced=stored.get("replaced"),
            fact_key=fact_key,
            fact_value=fact_value,
            confidence=round(max(0.0, min(1.0, confidence)), 4),
            status=status,
            history=history,
            reconciled_from=reconciled_from,
        )

    def stored(self) -> Any:
        if self.source is InfoSource.UNKNOWN and not self.topic and not self.fact_key:
            return self.text
        fact: dict[str, Any] = {
            "text": self.text,
            "topic": self.topic,
            "source": self.source.value,
            "source_request_id": self.source_request_id,
            "told_at": self.told_at,
            "confidence": self.confidence,
            "status": self.status,
        }
        if self.fact_key:
            fact["fact_key"] = self.fact_key
            fact["fact_value"] = self.fact_value or self.text
        if self.history:
            fact["history"] = [dict(h) for h in self.history[-MAX_FACT_HISTORY:]]
        if self.reconciled_from:
            fact["reconciled_from"] = dict(self.reconciled_from)
        if self.replaced:
            fact["replaced"] = dict(self.replaced)
        return fact


def _same(one: str, other: str) -> bool:
    return " ".join(one.lower().split()) == " ".join(other.lower().split())


def _same_fact(existing: PersonFact, text: str, fact_key: str, fact_value: str) -> bool:
    if _same(existing.text, text):
        return True
    if (
        fact_key
        and fact_key in SINGLETON_PERSON_FACT_KEYS
        and existing.fact_key == fact_key
        and existing.fact_value
        and fact_value
        and _same(existing.fact_value, fact_value)
    ):
        return True
    return False


def _same_slot(existing: PersonFact, topic: str, fact_key: str) -> bool:
    if topic and existing.topic == topic:
        return True
    if fact_key and fact_key in SINGLETON_PERSON_FACT_KEYS and existing.fact_key == fact_key:
        return True
    return False


class PersonFacts:
    """The facts of one person while something said about them is worked in."""

    def __init__(self, stored: Iterable[Any] = ()) -> None:
        self._facts = [fact for fact in map(PersonFact.of, stored) if fact is not None]

    def __iter__(self) -> Iterator[PersonFact]:
        return iter(self._facts)

    def tell(
        self,
        text: str,
        topic: str,
        source: InfoSource,
        *,
        source_request_id: Optional[str],
        at: Optional[str],
        fact_key: str = "",
        fact_value: str = "",
        confidence: Optional[float] = None,
        reconciled_from: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Add a fact, or update the active fact for the same topic/key while preserving history.

        Hearing the same again changes nothing, and only the owner overrules the owner.
        """
        derived_key, derived_val = canonical_person_fact(topic, text) if topic else ("", text)
        eff_key = (fact_key or "").strip() or derived_key
        eff_val = (fact_value or "").strip() or derived_val
        eff_conf = (
            round(max(0.0, min(1.0, float(confidence))), 4)
            if confidence is not None
            else (0.90 if source.is_owner else 0.85)
        )
        if any(_same_fact(f, text, eff_key, eff_val) for f in self._facts):
            return False
        new = PersonFact(
            text=text,
            topic=topic,
            source=source,
            source_request_id=source_request_id,
            told_at=at,
            fact_key=eff_key,
            fact_value=eff_val,
            confidence=eff_conf,
            status="active",
            reconciled_from=dict(reconciled_from) if reconciled_from else None,
        )
        for index, known in enumerate(self._facts):
            if _same_slot(known, topic, eff_key):
                if known.source.is_owner and not source.is_owner:
                    return False
                before = known.stored()
                if isinstance(before, dict):
                    before.pop("replaced", None)
                prev_snapshot: dict[str, Any] = {
                    "text": known.text,
                    "topic": known.topic,
                    "fact_key": known.fact_key,
                    "fact_value": known.fact_value or known.text,
                    "source": known.source.value,
                    "source_request_id": known.source_request_id,
                    "told_at": known.told_at,
                    "replaced_at": at,
                    "confidence": known.confidence,
                    "status": "superseded",
                }
                new_history = (*known.history, prev_snapshot)[-MAX_FACT_HISTORY:]
                self._facts[index] = PersonFact(
                    text=text,
                    topic=topic,
                    source=source,
                    source_request_id=source_request_id,
                    told_at=at,
                    replaced=before if isinstance(before, Mapping) else None,
                    fact_key=eff_key,
                    fact_value=eff_val,
                    confidence=eff_conf,
                    status="active",
                    history=new_history,
                    reconciled_from=dict(reconciled_from) if reconciled_from else None,
                )
                return True
        self._facts = [*self._facts, new][-MAX_FACTS:]
        return True

    def edit(self, texts: Sequence[str], source: InfoSource, *, at: str) -> None:
        """Make this the complete list, as the memory window does. Known ones keep their source."""
        kept: list[PersonFact] = []
        for text in texts:
            if any(_same(f.text, text) for f in kept):
                continue
            known = next((f for f in self._facts if _same(f.text, text)), None)
            if known is not None:
                kept.append(known)
            else:
                t = topic_of(text)
                fk, fv = canonical_person_fact(t, text) if t else ("", text)
                kept.append(
                    PersonFact(
                        text=text,
                        topic=t,
                        source=source,
                        source_request_id=None,
                        told_at=at,
                        fact_key=fk,
                        fact_value=fv,
                        confidence=0.90 if source.is_owner else 0.85,
                        status="active",
                    )
                )
        self._facts = kept[-MAX_FACTS:]

    def absorb(self, others: Iterable[PersonFact]) -> list[str]:
        """Take over the facts of a second profile of this person. Returns the new ones."""
        added: list[str] = []
        for fact in others:
            if not any(
                _same_fact(f, fact.text, fact.fact_key, fact.fact_value)
                or _same_slot(f, fact.topic, fact.fact_key)
                for f in self._facts
            ):
                self._facts.append(fact)
                added.append(fact.text)
        return added

    def give_back(self, texts: Iterable[str]) -> None:
        """Remove facts that came from another profile."""
        gone = list(texts)
        self._facts = [f for f in self._facts if not any(_same(f.text, text) for text in gone)]

    def take_back(self, request_id: str) -> bool:
        """Undo what one message said, and bring back what it had replaced."""
        kept: list[PersonFact] = []
        for fact in self._facts:
            if fact.source_request_id != request_id:
                kept.append(fact)
            elif (before := PersonFact.of(fact.replaced)) is not None:
                kept.append(before)
        changed = kept != self._facts
        self._facts = kept
        return changed

    def to_json(self) -> str:
        return json.dumps([fact.stored() for fact in self._facts], ensure_ascii=False)
