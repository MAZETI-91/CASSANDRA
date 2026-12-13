"""Facts about one person as they are stored, each with whose word it is (M5.6.2).

Kept in ``memory_people.relevant_context_json``. Who somebody is and what they are called has
columns of its own, and what happened is an episode.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

from continual_learning.memory.name_provenance import InfoSource, info_source
from core.person_facts import topic_of

MAX_FACTS = 40


@dataclass(frozen=True)
class PersonFact:
    """``topic`` is empty for a free note. ``source`` is UNKNOWN for notes from before sources were kept.

    ``replaced`` holds the earlier fact on the same topic, so that this one can be taken back.
    """

    text: str
    topic: str = ""
    source: InfoSource = InfoSource.UNKNOWN
    source_request_id: Optional[str] = None
    told_at: Optional[str] = None
    replaced: Optional[Mapping[str, Any]] = None

    @classmethod
    def of(cls, stored: Any) -> Optional["PersonFact"]:
        if isinstance(stored, cls):
            return stored
        if isinstance(stored, str):
            return cls(stored.strip()) if stored.strip() else None
        if not isinstance(stored, Mapping) or not str(stored.get("text") or "").strip():
            return None
        return cls(
            text=str(stored["text"]).strip(),
            topic=str(stored.get("topic") or ""),
            source=info_source(stored.get("source")),
            source_request_id=stored.get("source_request_id"),
            told_at=stored.get("told_at"),
            replaced=stored.get("replaced"),
        )

    def stored(self) -> Any:
        if self.source is InfoSource.UNKNOWN and not self.topic:
            return self.text
        fact = {
            "text": self.text, "topic": self.topic, "source": self.source.value,
            "source_request_id": self.source_request_id, "told_at": self.told_at,
        }
        return {**fact, "replaced": dict(self.replaced)} if self.replaced else fact


def _same(one: str, other: str) -> bool:
    return " ".join(one.lower().split()) == " ".join(other.lower().split())


class PersonFacts:
    """The facts of one person while something said about them is worked in."""

    def __init__(self, stored: Iterable[Any] = ()) -> None:
        self._facts = [fact for fact in map(PersonFact.of, stored) if fact is not None]

    def __iter__(self) -> Iterator[PersonFact]:
        return iter(self._facts)

    def tell(
        self, text: str, topic: str, source: InfoSource, *, source_request_id: Optional[str], at: Optional[str]
    ) -> bool:
        """Add a fact, or put it in place of what was said about the same topic before.

        Hearing the same again changes nothing, and only the owner overrules the owner.
        """
        if any(_same(f.text, text) for f in self._facts):
            return False
        new = PersonFact(text, topic, source, source_request_id, at)
        for index, known in enumerate(self._facts):
            if topic and known.topic == topic:
                if known.source.is_owner and not source.is_owner:
                    return False
                before = known.stored()
                if isinstance(before, dict):
                    before.pop("replaced", None)
                self._facts[index] = PersonFact(text, topic, source, source_request_id, at, before)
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
            kept.append(known or PersonFact(text, topic_of(text), source, None, at))
        self._facts = kept[-MAX_FACTS:]

    def absorb(self, others: Iterable[PersonFact]) -> list[str]:
        """Take over the facts of a second profile of this person. Returns the new ones."""
        added: list[str] = []
        for fact in others:
            if not any(_same(f.text, fact.text) or (fact.topic and f.topic == fact.topic) for f in self._facts):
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
