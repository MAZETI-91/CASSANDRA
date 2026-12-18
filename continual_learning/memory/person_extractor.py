"""Keeps the user's list of people in step with what they say about others (M5.6.2).

It looks after who people are, what they are called, and lasting facts about them. What
happened with them becomes a story, which ``MemoryExtractor`` writes and links.

``read`` finds out what a message says about whom and stores nothing, so a reply can build
on it at once. ``learn`` stores it. Both are idempotent: the same message read twice, before
the reply and after it, leaves one person with the same names.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Iterable, Optional, Sequence

from continual_learning.memory.longitudinal_memory import EpisodeRecord, PersonRecord
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.name_provenance import (
    NameLedger,
    InfoSource,
    PersonNames,
    StatedNames,
    name_key,
)
from continual_learning.social_memory import UNSPECIFIED_RELATIONSHIPS, relationships_agree
from core.person_briefing import PersonBrief
from core.person_facts import FactStatement, read_facts
from core.person_names import (
    _FUNCTION_WORDS,
    _HONORIFICS,
    Introduction,
    NameKind,
    NameStatement,
    RoleMention,
    is_about_something_else,
    is_part_of_name,
    is_possessor,
    may_be_named_next,
    read_bare_names,
    read_introductions,
    read_name,
    read_name_before,
    read_name_statements,
    read_role_mentions,
    subject_name,
    told_sentences,
    who_is_named,
)
from core.relationships import RELATION_WORDS, read_owner_statement

logger = logging.getLogger(__name__)

_DISAMBIGUATOR = {"classmate": "teman kampus", "colleague": "rekan kerja"}
_ONLY_ONE = frozenset({"partner", "mother", "father"})  # "pacarku" needs no name to be somebody
_LOOK_BACK = 6  # earlier messages that "dia" may refer to

_WORD = r"[A-Za-z][a-zA-Z'\-]{1,20}"
# "Panggilan Laras bukan Lala tapi Ara", "bukan Cici, panggilannya Caca"
_ALIAS_CORRECTIONS = (
    re.compile(
        rf"\b(?:nama\s+)?panggilan(?:nya|\s+{_WORD}(?:\s+{_WORD}){{0,2}})?\s+bukan\s+(?P<wrong>{_WORD})"
        rf"\s*,?\s*(?:tapi|tetapi|melainkan|sebenarnya)\s+(?P<right>{_WORD})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bbukan\s+(?P<wrong>{_WORD})\s*,\s*(?:(?:nama\s+)?panggilannya|(?:aku|saya|gue)\s+(?:(?:biasa(?:nya)?|sering)\s+)?"
        rf"(?:me)?(?:manggil|panggil)(?:nya|\s+dia))\s+(?P<right>{_WORD})\b",
        re.IGNORECASE,
    ),
)
_SAME_PERSON_RE = re.compile(
    r"(?P<and>\s+(?:dan|sama|dengan)\s+)(?P<other>(?:(?!\b(?:dan|sama|dengan|bukan)\b)[^,.!?])+?)\s+(?:itu\s+|adalah\s+)*orang\s+yang\s+sama\b",
    re.IGNORECASE,
)
_CALLS_RE = re.compile(r"\W*(?:me)?(?:manggil|panggil)", re.IGNORECASE)
_CLAUSE_BREAK_RE = re.compile(r"[,;]|\b(?:tapi|tetapi|sedangkan|sementara|kalau|kalo|dan)\b", re.IGNORECASE)
_FORMERLY_RE = re.compile(r"\b(?:dulu|dulunya|awalnya|tadinya|sebelumnya)\b", re.IGNORECASE)
_PRONOUN_FIRST_RE = re.compile(
    r"^(?P<lead>\s*(?:(?:sekarang|jadi|udah|sudah|terus|trus|akhirnya|malah|baru)\s+)*)(?:dia|doi|ia|beliau|orangnya)\b",
    re.IGNORECASE,
)
# "Cinta bukan pacarku lagi. Kami cuma teman": the second sentence is about Cinta as well
_GOES_ON_RE = re.compile(
    r"^\W*(?:(?:sekarang|jadi|udah|sudah|terus|trus|tapi|soalnya|memang|emang)\s+)*"
    r"(?:kami|kita|dia|doi|beliau|cuma|cuman|hanya)\b",
    re.IGNORECASE,
)
_ABOUT_RELATIONSHIP_RE = re.compile(rf"\b(?:{RELATION_WORDS}|pacaran|jadian|putus)", re.IGNORECASE)
_STORY_TELLER_RE = re.compile(r"\bpengguna\b", re.IGNORECASE)  # stored stories say it for "aku"


@dataclass(frozen=True)
class PersonNews:
    """What one message says about one person.

    ``person_id`` belongs to somebody who was known before; ``relationship`` is then the
    stored one unless the message gives another. ``is_introduced`` is False when the message
    only adds names or facts to that person.
    """

    name: str
    relationship: Optional[str] = None
    names: StatedNames = StatedNames()
    facts: tuple[FactStatement, ...] = ()
    person_id: Optional[str] = None
    is_introduced: bool = False
    is_news: bool = False


@dataclass
class _Mentioned:
    """Somebody a message speaks of, while it is being read."""

    spans: list[tuple[int, int]]
    name: Optional[str] = None
    relationship: Optional[str] = None
    person: Optional[PersonRecord] = None
    introduction: Optional[Introduction] = None
    is_new: bool = False  # "aku punya pacar", still without a name
    is_unclear: bool = False  # "temenku", when there are several
    statements: list[NameStatement] = field(default_factory=list)
    facts: list[FactStatement] = field(default_factory=list)

    @property
    def names(self) -> tuple[str, ...]:
        return (*((self.name,) if self.name else ()), *(self.person.all_names if self.person else ()))

    @property
    def can_be_meant(self) -> bool:
        """Whether "dia" may be this person. "Temenku" without a name could be anybody."""
        return self.name is not None or self.is_new or self.relationship in _ONLY_ONE

    def answers_to(self, name: str) -> bool:
        return any(name_key(n) == name_key(name) or is_part_of_name(name, n) for n in self.names)

    def last_before(self, position: int) -> int:
        return max((end for start, end in self.spans if start < position), default=-1)


def _known(person: PersonRecord) -> _Mentioned:
    return _Mentioned([], person.canonical_name, person.relationship_to_user, person)


def _overlap(one: tuple[int, int], other: tuple[int, int]) -> bool:
    return one[0] < other[1] and other[0] < one[1]


def _brief(names: PersonNames, relationship: Optional[str], person_id: Optional[str]) -> PersonBrief:
    return PersonBrief(
        name=names.canonical,
        relationship=None if relationship in UNSPECIFIED_RELATIONSHIPS else relationship,
        common_names=tuple(names.common_aliases),
        nickname=names.nickname,
        person_id=person_id,
        chosen_name=names.chosen,
    )


def brief_of(person: PersonRecord) -> PersonBrief:
    """What the reply has to know about a stored person."""
    return _brief(person.names, person.relationship_to_user, person.person_id)


class PersonExtractor:
    def __init__(self, manager: MemoryManager) -> None:
        self._manager = manager
        self.last_written_ids: tuple[str, ...] = ()

    @property
    def _store(self):
        return self._manager.longitudinal

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def read(self, text: str, *, recent_user_messages: Sequence[str] = ()) -> list[PersonNews]:
        """What ``text`` says about people. ``recent_user_messages`` tell who "dia" is."""
        people = self._store.list_people(status="active", limit=200)
        return self._read(text, people, recent_user_messages)

    def preview(self, text: str, *, recent_user_messages: Sequence[str] = ()) -> list[PersonBrief]:
        """What would be known after ``learn``, for a message that is not to be stored."""
        people = self._store.list_people(status="active", limit=200)
        briefs: list[PersonBrief] = []
        for news in self._read(text, people, recent_user_messages):
            person = next(
                (
                    p for p in people
                    if p.person_id == news.person_id
                    or (news.is_introduced and p.relationship_to_user == news.relationship and p.names.knows(news.name))
                ),
                None,
            )
            names = person.names if person else PersonNames(news.name, [], None, NameLedger())
            names.state(news.names, InfoSource.UNKNOWN, source_request_id=None, at="")
            briefs.append(_brief(names, news.relationship, person.person_id if person else None))
        return briefs

    def is_only_about_attributes(self, text: str) -> bool:
        """Whether ``text`` says who somebody is or what they are called, and nothing else."""
        return len(re.findall(r"\w+", self.without_attributes(text))) < 4

    def without_attributes(self, text: str) -> str:
        """``text`` without the parts that only say who somebody is or what they are called.

        "Kami baru jadian" stays, because that is something that happened.
        """
        known = [n for p in self._store.list_people(status="active", limit=200) for n in p.all_names]
        told = [*(i for i in read_introductions(text) if not i.is_news), *self._statements(text, known)]
        for start, end in sorted(((t.start, t.end) for t in told), reverse=True):
            text = f"{text[:start]} {text[end:]}"
        return text

    @property
    def _own_names(self) -> tuple[str, ...]:
        return self._manager.active_profile.known_names

    def _statements(self, text: str, known: Iterable[str]) -> list[NameStatement]:
        return read_name_statements(text, known_names=tuple(known), own_names=self._own_names)

    def _read(
        self,
        text: str,
        people: Sequence[PersonRecord],
        recent: Sequence[str],
        *,
        skip: frozenset[str] = frozenset(),
    ) -> list[PersonNews]:
        mentioned, statements = self._mentioned(text, people)
        own_keys = {name_key(n) for n in self._own_names}
        loose: list[NameStatement] = []
        for statement in statements:
            if name_key(statement.name) in skip:
                continue
            whom = self._whom(statement, text, mentioned)
            if whom is not None:
                whom.statements.append(statement)
            elif (
                statement.kind is NameKind.FULL
                and statement.about
                and name_key(statement.about) not in own_keys
                and len(statement.name.split()) >= 2
            ):
                # Explicit full-name definition for a named alias ("Nama lengkap Cici adalah Cinta Dina Puspita.")
                # creates a grounded person record with canonical full name + alias even before a separate intro turn.
                alias_stmt = NameStatement(
                    NameKind.NICKNAME,
                    statement.about,
                    statement.start,
                    statement.end,
                    about=statement.about,
                )
                mentioned.append(
                    _Mentioned(
                        [(statement.start, statement.end)],
                        name=statement.name,
                        relationship=None,
                        statements=[statement, alias_stmt],
                    )
                )
            elif not (statement.about or statement.about_relation or any(m.can_be_meant for m in mentioned)):
                loose.append(statement)
        unclear = not any(m.can_be_meant for m in mentioned)
        if loose:
            whom = self._from_context(text, loose, people, recent)
            if whom is not None:
                whom.statements = loose
                mentioned.append(whom)
        fact_names: list[str] = []
        seen_fact_names: set[str] = set()
        for m in (*mentioned, *map(_known, people)):
            for n in m.names:
                nk = name_key(n)
                if nk and nk not in seen_fact_names:
                    seen_fact_names.add(nk)
                    fact_names.append(n)
                if " " in n:
                    first = n.split()[0]
                    fk = first.lower()
                    if len(first) >= 2 and fk not in _HONORIFICS and fk not in _FUNCTION_WORDS and fk not in seen_fact_names:
                        seen_fact_names.add(fk)
                        fact_names.append(first)
        for fact in read_facts(text, known_names=fact_names):
            whom = self._whom(fact, text, mentioned)
            if whom is None and unclear and not fact.about and not fact.about_relation:
                whom = self._from_context(text, (), people, recent)
                mentioned += [whom] if whom is not None else []
                unclear = False
            if whom is not None:
                whom.facts.append(fact)
        return [news for news in map(self._news_about, mentioned) if news is not None]

    def _mentioned(
        self, text: str, people: Sequence[PersonRecord], *, is_earlier: bool = False
    ) -> tuple[list[_Mentioned], list[NameStatement]]:
        """Everybody ``text`` speaks of, and everything it says about names.

        What an earlier message told is known by now: the name it gave is in ``people``, and
        so is the one it introduced with "aku punya pacar".
        """
        own = {name_key(n) for n in self._own_names}
        found: list[_Mentioned] = []
        for intro in read_introductions(text):
            if name_key(intro.name) in own:
                continue
            known = next((m for m in found if m.name and self._same_in_text(m, intro)), None)
            if known is None:
                found.append(_Mentioned([(intro.start, intro.end)], intro.name, intro.relationship, introduction=intro))
                continue
            known.spans.append((intro.start, intro.end))
            if is_part_of_name(known.name or "", intro.name):
                known.name = intro.name

        statements = self._statements(
            text, [*(m.name for m in found if m.name), *(n for p in people for n in p.all_names)]
        )
        read = [*(m.introduction for m in found if m.introduction), *statements]
        statements += [
            s for s in read_bare_names(text, known_names=[n for p in people for n in p.all_names])
            if name_key(s.name) not in own and not any(_overlap((s.start, s.end), (r.start, r.end)) for r in read)
        ]
        # The name that a statement gives is no mention of somebody else with that name
        given = [
            (text.rfind(s.name, s.start, s.end), s.end) if s.name in text[s.start : s.end]
            else (text.lower().rfind(s.name.lower(), s.start, s.end), s.end)
            for s in statements
        ]

        in_message = len(found)
        everybody = [*((m.name or "",) for m in found), *(p.all_names for p in people)]
        for index, spans in who_is_named(text, everybody):
            own_spans = [s for s in spans if is_earlier or not any(_overlap(s, g) for g in given)]
            if not own_spans:
                continue
            if index < in_message:
                found[index].spans += own_spans
                continue
            person = people[index - in_message]
            same = next(
                (m for m in found[:in_message] if any(_overlap(a, b) for a in m.spans for b in own_spans)), None
            )
            if same is not None:
                same.spans += own_spans
            else:
                found.append(_Mentioned(own_spans, person.canonical_name, person.relationship_to_user, person))
        for role in read_role_mentions(text):
            self._add_role(replace(role, is_new=False) if is_earlier else role, found, statements, people)
            if is_earlier and role.is_new and found and found[-1].name is None:
                found[-1].is_new = True
        return found, statements

    @staticmethod
    def _same_in_text(mentioned: _Mentioned, intro: Introduction) -> bool:
        if name_key(mentioned.name) == name_key(intro.name):
            return True
        return mentioned.relationship == intro.relationship and (
            is_part_of_name(mentioned.name or "", intro.name) or is_part_of_name(intro.name, mentioned.name or "")
        )

    @staticmethod
    def _add_role(
        role: RoleMention,
        found: list[_Mentioned],
        statements: Sequence[NameStatement],
        people: Sequence[PersonRecord],
    ) -> None:
        span = (role.start, role.end)
        if any(_overlap(span, s) for m in found for s in m.spans):
            return
        around = next((s for s in statements if _overlap(span, (s.start, s.end))), None)
        if around is not None and around.about_relation != role.relationship:
            return  # "temenku biasa manggil dia Cinta": the friend only does the calling
        introduced = [m for m in found if m.introduction and m.relationship == role.relationship]
        if len(introduced) == 1:
            introduced[0].spans.append(span)
            return
        same = [p for p in people if p.relationship_to_user == role.relationship] if not role.is_new else []
        if len(same) == 1:
            known = next((m for m in found if m.person is same[0]), None)
            if known is None:
                found.append(_Mentioned([span], same[0].canonical_name, role.relationship, same[0]))
            else:
                known.spans.append(span)
            return
        unnamed = next((m for m in found if m.name is None and m.relationship == role.relationship), None)
        if unnamed is not None:
            unnamed.spans.append(span)
        else:
            found.append(
                _Mentioned(
                    [span], None, role.relationship,
                    is_new=role.is_new, is_unclear=len(same) > 1 or len(introduced) > 1,
                )
            )

    def _whom(
        self, statement: NameStatement | FactStatement, text: str, mentioned: Sequence[_Mentioned]
    ) -> Optional[_Mentioned]:
        """Whom it is about, or None when that takes guessing."""
        if statement.about:
            called = [m for m in mentioned if m.answers_to(statement.about or "")]
            return called[0] if len(called) == 1 else None
        if statement.about_relation:
            meant = [m for m in mentioned if m.relationship == statement.about_relation]
            return meant[0] if len(meant) == 1 else None
        # In "Rina manggil dia Cinci" the one who calls is not the one who is called
        mentioned = [
            m for m in mentioned
            if m.can_be_meant and not any(_overlap(s, (statement.start, statement.end)) for s in m.spans)
        ]
        if not mentioned:
            return None
        if statement.kind is NameKind.INTRODUCED:  # "Namanya Cinta" is about the one just mentioned
            last = max(mentioned, key=lambda m: m.last_before(statement.start))
            between = text[max(0, last.last_before(statement.start)) : statement.start]
            return last if last.last_before(statement.start) >= 0 and self._can_be_named(last, between) else None
        # "..., Rina, temanku, manggil dia Cinci" does not say what Rina is called
        is_call = _CALLS_RE.match(text, statement.start) is not None
        if is_call and any(
            m.introduction and not re.search(r"\w", text[m.last_before(statement.start) : statement.start])
            for m in mentioned
        ):
            return None
        if len(mentioned) == 1:
            return mentioned[0]
        for sentence in reversed([s for s in told_sentences(text) if s.start <= statement.start]):
            here = [m for m in mentioned if sentence.start <= m.last_before(statement.start)]
            if len(here) == 1:
                return here[0]
            if here:
                # "pacarku namanya Cinta, temanku namanya Budi, biasa dipanggil Bud"
                # or "Budi kuliah di ITB, sedangkan Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat"
                nearest = max(here, key=lambda m: m.last_before(statement.start))
                between = text[nearest.last_before(statement.start) : statement.start]
                follows = sentence.start <= statement.start < sentence.start + len(sentence.text)
                if follows and nearest.introduction and len(between.split()) <= 3:
                    return nearest
                if follows and isinstance(statement, FactStatement):
                    # Resolve "dia" in a follow-up clause only when the immediately preceding
                    # clause in the same sentence unambiguously belongs to a single person.
                    before_stmt = text[sentence.start : statement.start].rstrip(" ,;:-")
                    breaks = [m.end() for m in _CLAUSE_BREAK_RE.finditer(before_stmt)]
                    prev_clause_start = sentence.start + (breaks[-1] if breaks else 0)
                    in_prev_clause = [
                        m for m in here if prev_clause_start <= m.last_before(statement.start)
                    ]
                    if len(in_prev_clause) == 1:
                        return in_prev_clause[0]
                return None
        return None

    @staticmethod
    def _can_be_named(mentioned: _Mentioned, between: str) -> bool:
        return mentioned.name is not None or may_be_named_next(between, is_new=mentioned.is_new)

    def _from_context(
        self, text: str, statements: Sequence[NameStatement], people: Sequence[PersonRecord], recent: Sequence[str]
    ) -> Optional[_Mentioned]:
        """Whom "dia" means when the message itself does not say."""
        names = [n for p in people for n in p.all_names]
        earlier = [m for m in recent if (m or "").strip() and m.strip() != text.strip()]
        for message in reversed(earlier[-_LOOK_BACK:]):
            mentioned, _ = self._mentioned(message, people, is_earlier=True)
            if is_about_something_else(message, known_names=names):
                return None
            if len(mentioned) > 1:
                return None
            if mentioned:
                whom = mentioned[0]
                if any(s.kind is NameKind.INTRODUCED for s in statements):
                    between = f"{message[whom.last_before(len(message)) :]} {text[: statements[0].start]}"
                    return whom if self._can_be_named(whom, between) else None
                return whom if whom.can_be_meant else None
        if any(s.kind is NameKind.INTRODUCED for s in statements):
            return None
        for statement in statements:
            text = text.replace(statement.name, " ")
        resolved = self._store.resolve_person_references(text)
        if resolved.is_single_entity:
            return _known(resolved.matched_people[0])
        return None

    @staticmethod
    def _news_about(mentioned: _Mentioned) -> Optional[PersonNews]:
        if mentioned.is_unclear:
            return None
        bare = [s.name for s in mentioned.statements if s.kind is NameKind.INTRODUCED]
        full = [s.name for s in mentioned.statements if s.kind is NameKind.FULL]
        common = [s.name for s in mentioned.statements if s.kind is NameKind.COMMON]
        nicknames = [s for s in mentioned.statements if s.kind is NameKind.NICKNAME]
        name = mentioned.name
        if name is None:
            name = next(iter([*bare, *full, *common, *(s.name for s in nicknames)]), None)
            if name is None:
                return None
        else:
            # "Namanya Rina" after Cinta was mentioned is about somebody else
            full += [n for n in bare if is_part_of_name(name, n)]
        names = StatedNames(
            full=max(full, key=len) if full else None,
            common=tuple(dict.fromkeys(common)),
            nicknames=tuple(dict.fromkeys(s.name for s in nicknames if not s.also)),
            extra_nicknames=tuple(dict.fromkeys(s.name for s in nicknames if s.also)),
        )
        introduction = mentioned.introduction
        is_introduced = introduction is not None or mentioned.person is None
        if not is_introduced and not names and not mentioned.facts:
            return None
        return PersonNews(
            name=name,
            relationship=mentioned.relationship,
            names=names,
            facts=tuple(mentioned.facts),
            person_id=None if introduction is not None or mentioned.person is None else mentioned.person.person_id,
            is_introduced=is_introduced,
            is_news=introduction is not None and introduction.is_news,
        )

    # ------------------------------------------------------------------
    # Storing
    # ------------------------------------------------------------------

    def learn(
        self,
        text: str,
        *,
        recent_user_messages: Sequence[str] = (),
        source_request_id: Optional[str] = None,
        relationships_settled: bool = False,
        now_utc: Optional[datetime] = None,
    ) -> list[PersonRecord]:
        """Store what ``text`` says about people. Returns whom it introduced, named, or gave
        another relationship; somebody it only tells a fact about is not among them.

        ``relationships_settled`` is for a message whose changes to a relationship were taken
        in already, by somebody who knew more about the conversation.
        """
        store = self._store
        before = {p.person_id: p.all_names for p in store.list_people(status="active", limit=200)}
        touched: dict[str, PersonRecord] = {}
        written: list[str] = []

        def mark_written(person: Optional[PersonRecord]) -> None:
            if person is not None and person.person_id not in written:
                written.append(person.person_id)

        def note(person: Optional[PersonRecord]) -> None:
            if person is not None:
                touched[person.person_id] = person
                mark_written(person)

        def store_news(item: PersonNews) -> None:
            person, wrote_facts = self._store_news(item, source_request_id, now_utc)
            if item.is_introduced or item.names:
                note(person)
            elif wrote_facts:
                mark_written(person)

        corrected = self._correct_alias(text, recent_user_messages, source_request_id)
        note(corrected[0] if corrected else None)
        skip = corrected[1] if corrected else frozenset()
        people = store.list_people(status="active", limit=200)
        news = self._read(text, people, recent_user_messages, skip=skip)
        for item in sorted(news, key=lambda n: not n.is_news):
            if item.is_news:
                store_news(item)
        if not relationships_settled:
            for person in self._update_relationships(text, source_request_id):
                note(person)
        for item in news:
            if not item.is_news:
                store_news(item)
        note(self._merge_if_same(text, source_request_id))

        changed = {i for i, p in touched.items() if p.all_names != before.get(i)}
        if changed:
            self.connect_stories(changed)
        self.last_written_ids = tuple(written)
        current = (store.get_person(person_id) for person_id in touched)
        return [p for p in current if p is not None and p.status == "active"]

    def _store_news(
        self, news: PersonNews, source_request_id: Optional[str], now_utc: Optional[datetime]
    ) -> tuple[Optional[PersonRecord], bool]:
        said = {"source_request_id": source_request_id, "now_utc": now_utc}
        try:
            if news.person_id is not None:
                person = self._store.name_person(news.person_id, news.names, **said)
            else:
                relationship = news.relationship or "acquaintance"
                person, _ = self._store.upsert_person(
                    canonical_name=news.name,
                    relationship_to_user=relationship,
                    relationship_status="ended" if relationship == "ex_partner" else "active",
                    names=news.names,
                    disambiguator=_DISAMBIGUATOR.get(relationship),
                    confidence=0.92 if news.is_news else 0.88,
                    introduces=not news.is_news,
                    **said,
                )
            wrote_facts = False
            if news.facts:
                wrote_facts = bool(self._store.note_facts(person.person_id, news.facts, **said))
                if not wrote_facts and source_request_id:
                    refreshed = self._store.get_person(person.person_id)
                    wrote_facts = bool(
                        refreshed and any(f.source_request_id == source_request_id for f in refreshed.facts)
                    )
            return person, wrote_facts
        except Exception as exc:
            logger.info("Person not stored: %s", type(exc).__name__)
            return None, False

    def _correct_alias(
        self, text: str, recent: Sequence[str], source_request_id: Optional[str]
    ) -> Optional[tuple[PersonRecord, frozenset[str]]]:
        """"Panggilan Laras bukan Lala tapi Ara": replace the wrong name."""
        told = ". ".join(s.text.rstrip(".! ") for s in told_sentences(text))
        match = next((m for m in (p.search(told) for p in _ALIAS_CORRECTIONS) if m), None)
        if match is None:
            return None
        wrong, right = (w[:1].upper() + w[1:] for w in (match.group("wrong"), match.group("right")))
        history = [{"role": "user", "content": m} for m in recent if m and m.strip() != text.strip()]
        for question in (told.replace(match.group("right"), " "), wrong):
            found = self._store.resolve_person_references(question, history=history)
            if found.is_single_entity:
                person_id = found.matched_people[0].person_id
                person = self._store.replace_person_alias(
                    person_id,
                    wrong,
                    right,
                    source="explicit_user_alias_correction",
                    source_request_id=source_request_id,
                )
                return person, frozenset({name_key(wrong), name_key(right)})
        return None

    def _update_relationships(self, text: str, source_request_id: Optional[str]) -> list[PersonRecord]:
        """"Cinta sekarang bukan pacarku lagi, kami cuma teman", about somebody already known."""
        people = self._store.list_people(status="active", limit=200)
        updated: list[PersonRecord] = []
        for person in people:
            statement = read_owner_statement(self._said_about(person, text, people), names=person.all_names)
            if statement is None:
                continue
            relationship = statement.relationship
            if relationship is None and statement.denied == "partner" and statement.ended:
                relationship = "ex_partner"
            elif relationship is None and person.relationship_to_user == statement.denied:
                relationship = "other"
            if relationship is None or relationship == person.relationship_to_user:
                continue
            updated.append(
                self._store.update_person(
                    person.person_id,
                    relationship_to_user=relationship,
                    relationship_status="ended" if relationship == "ex_partner" else "active",
                    note="owner_statement_update",
                    source_request_id=source_request_id,
                )
            )
        return updated

    @staticmethod
    def _said_about(person: PersonRecord, text: str, people: Sequence[PersonRecord]) -> str:
        """The clauses of ``text`` that are about ``person``.

        In "Rina bukan pacarku, pacarku itu Cinta" nothing is denied about Cinta.
        """
        names = [p.all_names for p in people]
        mine = people.index(person)
        kept: list[str] = []
        about_them = False
        for sentence in told_sentences(text):
            about_them = bool(
                about_them
                and kept
                and _ABOUT_RELATIONSHIP_RE.search(kept[-1])
                and _GOES_ON_RE.match(sentence.text)
            )
            position = 0
            for gap in [*_CLAUSE_BREAK_RE.finditer(sentence.text), None]:
                end = gap.start() if gap else len(sentence.text)
                clause = sentence.text[position:end]
                spans = next((spans for i, spans in who_is_named(clause, names) if i == mine), frozenset())
                if any(not is_possessor(clause, start) for start, _ in spans):
                    about_them = True
                elif spans or subject_name(clause) is not None:
                    about_them = False
                if about_them and not _FORMERLY_RE.search(clause):
                    # "kami cuma teman" and "dia pacarku" stand for a clause with the name in it
                    kept.append(clause if spans else f"{person.canonical_name} {_PRONOUN_FIRST_RE.sub(r'\g<lead>', clause)}")
                position = gap.end() if gap else end
        return ". ".join(kept)

    def _merge_if_same(self, text: str, source_request_id: Optional[str]) -> Optional[PersonRecord]:
        """"Cinta dan Cici itu orang yang sama": only these words join two people."""
        for sentence in told_sentences(text):
            match = _SAME_PERSON_RE.search(sentence.text)
            one = read_name_before(sentence.text, match.start()) if match else None
            other = read_name(sentence.text, match.start("other"), whole_lower_case=True) if match else None
            if one is None or other is None:
                continue
            people = self._store.list_people(status="active", limit=200)
            found = [
                [people[i] for i, _ in who_is_named(name[0], [p.all_names for p in people])] for name in (one, other)
            ]
            if len(found[0]) == len(found[1]) == 1 and found[0][0].person_id != found[1][0].person_id:
                primary, duplicate = found[0][0], found[1][0]
                if primary.relationship_to_user in UNSPECIFIED_RELATIONSHIPS:
                    primary, duplicate = duplicate, primary  # what is known about the relationship stays
                return self._store.merge_people(primary.person_id, duplicate.person_id)
            for (person, *more), name in ((found[0] or (None,), other), (found[1] or (None,), one)):
                if person is not None and not more:
                    return self._store.name_person(
                        person.person_id, StatedNames(common=(name[0],)), source_request_id=source_request_id
                    )
        return None

    # ------------------------------------------------------------------
    # Stories that were told before the person was known
    # ------------------------------------------------------------------

    def connect_stories(self, person_ids: Optional[set[str]] = None) -> int:
        """Link stored stories to the people they name, and take over the names they give.

        Nothing is written that the user did not tell: the stories stay as they are.
        """
        linked = 0
        for _ in range(3):  # a name learned from one story can be the one another story uses
            new = self._store.link_stories(person_ids)
            linked += len(new)
            renamed = {p.person_id for story, p in new if self._take_names_from(story, p)}
            if not renamed:
                break
            person_ids = renamed
        return linked

    def _take_names_from(self, story: EpisodeRecord, person: PersonRecord) -> bool:
        told = _STORY_TELLER_RE.sub("aku", story.told_text)
        changed = False
        for news in self._read(told, self._store.list_people(status="active", limit=200), ()):
            is_them = news.person_id == person.person_id or (
                news.is_introduced
                and person.names.knows(news.name)
                and relationships_agree(news.relationship or "", person.relationship_to_user)
            )
            if not news.names or not is_them:
                continue
            named = self._store.name_person(
                person.person_id, news.names, source_request_id=story.source_request_id
            )
            changed = changed or named.all_names != person.all_names
        return changed
