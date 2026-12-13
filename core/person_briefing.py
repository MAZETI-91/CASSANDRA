"""Keeps a reply in step with what is known about the people it is about (M5.6.2).

``people_guidance`` tells the model who a message is about and what they are called. A
small model now and then asks for it anyway, so ``drop_answered_questions`` takes questions
out of the reply whose answer is known. ``spell_names`` repairs names it got wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Sequence

from core.person_names import (
    _EVERYDAY_NAMES,
    _FUNCTION_WORDS,
    _ORDINARY_WORDS,
    mentions,
)
from core.relationships import RELATION_WORDS, of_owner, relation_type, yours


class _Detail(Enum):
    NAME = auto()
    FULL_NAME = auto()
    COMMON_NAME = auto()
    NICKNAME = auto()
    ANY_CALL_NAME = auto()  # "dia dipanggil apa?", without saying by whom
    ALL_CALL_NAMES = auto()  # "ada panggilan lain?"
    RELATIONSHIP = auto()


@dataclass(frozen=True)
class PersonBrief:
    """What is known about somebody, from the side of the person CASSANDRA talks with."""

    name: str
    relationship: Optional[str] = None
    common_names: tuple[str, ...] = ()
    nickname: Optional[str] = None  # what that person calls them
    person_id: Optional[str] = None  # None for somebody who is not stored
    chosen_name: Optional[str] = None  # how they asked to be called themselves

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(n for n in (self.name, *self.common_names, self.nickname) if n))

    @property
    def is_complete(self) -> bool:
        """Whether nothing is left to ask about who they are and what they are called."""
        return bool(self.relationship and self.nickname and (self.common_names or " " not in self.name))

    def _knows(self, detail: _Detail) -> bool:
        if detail is _Detail.FULL_NAME:
            return " " in self.name
        if detail is _Detail.COMMON_NAME:
            return bool(self.common_names)
        if detail is _Detail.NICKNAME:
            return self.nickname is not None
        if detail is _Detail.ANY_CALL_NAME:
            return bool(self.common_names or self.nickname)
        if detail is _Detail.ALL_CALL_NAMES:
            return bool(self.common_names and self.nickname)
        if detail is _Detail.RELATIONSHIP:
            return self.relationship is not None
        return True


# ----------------------------------------------------------------------
# Before the reply
# ----------------------------------------------------------------------


def _quoted(names: Sequence[str]) -> str:
    return " atau ".join(f'"{n}"' for n in names)


def who_calls_them_what(person: PersonBrief) -> str:
    """Sentences that keep apart what others, the user, and the person themselves say."""
    parts = []
    if person.common_names:
        parts.append(f"Orang lain biasa memanggilnya {_quoted(person.common_names)}.")
    if person.nickname:
        parts.append(f'Pengguna punya panggilan sendiri untuknya: "{person.nickname}".')
    if person.chosen_name:
        parts.append(f'Dia sendiri minta dipanggil "{person.chosen_name}".')
    elif person.nickname:
        parts.append("Belum diketahui nama mana yang dia sendiri lebih suka.")
    return " ".join(parts)


def _described(person: PersonBrief) -> str:
    label = "Nama lengkap" if " " in person.name else "Nama"
    relationship = f", {of_owner(person.relationship, 'pengguna')}" if person.relationship else ""
    parts = [f'{label} "{person.name}"{relationship}.']
    if names := who_calls_them_what(person):
        parts.append(names)
    if len(person.names) > 1:
        parts.append("Semua nama ini milik SATU orang.")
    return " ".join(parts)


@dataclass(frozen=True)
class PeopleTold:
    """What a message tells about people, for the reply to it."""

    people: tuple[PersonBrief, ...] = ()
    is_introduction: bool = False  # the message holds nothing else
    learned_ids: tuple[str, ...] = ()  # all person_ids written in SQLite, including facts-only

    @property
    def needs_no_question(self) -> bool:
        return self.is_introduction and bool(self.people) and all(p.is_complete for p in self.people)

    @property
    def person_ids(self) -> tuple[str, ...]:
        return tuple(p.person_id for p in self.people if p.person_id)


def people_guidance(told: PeopleTold) -> str:
    """Lines for the turn guidance about the people in the last message."""
    people = told.people
    if not people:
        return ""
    lines = ["- ORANG YANG DICERITAKAN PENGGUNA (sudah kamu ketahui dari pesannya):"]
    lines += [f"  * {_described(p)}" for p in people]
    lines.append(
        "- JANGAN menanyakan lagi nama, panggilan, atau hubungan yang tertulis di atas, dan jangan "
        "menganggap nama-nama itu sebagai orang yang berbeda."
    )
    if not told.is_introduction or len(people) > 1:
        return "\n".join(lines)
    person = people[0]
    parts = ["nama lengkapnya" if " " in person.name else "namanya"]
    if person.common_names:
        parts.append("panggilan umumnya")
    if person.nickname:
        parts.append("panggilan khusus dari pengguna")
    if len(parts) > 1:
        lines.append(
            f"- Pesan ini memperkenalkan dia. Tunjukkan dengan santai bahwa kamu menangkap {', '.join(parts[:-1])} "
            f"dan {parts[-1]}: sebutkan semuanya dengan benar dalam 1 atau 2 kalimat yang hangat."
        )
    if told.needs_no_question:
        lines.append("- Tidak ada yang perlu ditanyakan. Cukup tanggapi, tanpa pertanyaan.")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# After the reply
# ----------------------------------------------------------------------

_WHAT = r"\b(?:apa(?:an)?|siapa)\b"
_CALL = (
    r"\b(?:dipanggil|disapa|disebut|(?:me)?manggil(?:nya)?|panggil(?:nya)?|(?:me)?nyebut(?:nya)?|"
    r"menyapa(?:nya)?|kupanggil)\b"
)
_CALL_NAME = r"\b(?:(?:nama\s+)?panggilan|julukan|sebutan|nickname|nama\s+(?:lain|kecil|beken|akrab))(?:nya|mu)?\b"
_THEIR_NAME = (
    rf"\bnama(?:nya|\s+(?:dia|lengkap(?:nya)?|panjang(?:nya)?|asli(?:nya)?|(?:si\s+)?(?:{RELATION_WORDS})(?:mu|\s+kamu)))\b"
)
_YOU = r"(?:kamu|kmu|lo|lu|elo|anda)"
_THEM = r"(?:dia|doi|beliau|orangnya|orang\s+ini)"

_ASKS_CALL_NAME_RE = re.compile(
    rf"{_WHAT}.*(?:{_CALL}|{_CALL_NAME})|(?:{_CALL}|{_CALL_NAME}).*{_WHAT}|"
    rf"\b(?:punya|ada|pakai|pake)\b.*{_CALL_NAME}|{_CALL}.*\batau\b",
    re.IGNORECASE,
)
_ASKS_NAME_RE = re.compile(
    rf"{_WHAT}.*{_THEIR_NAME}|{_THEIR_NAME}.*{_WHAT}|\b(?:tau|tahu|kenal)\b.*{_THEIR_NAME}\W*$", re.IGNORECASE
)
_FULL_NAME_RE = re.compile(r"\b(?:lengkap|panjang|asli)(?:nya)?\b", re.IGNORECASE)
_BY_OTHERS_RE = re.compile(
    r"\b(?:orang|org|teman|temen|keluarga|mereka|yang\s+lain|lainnya|umum(?:nya)?|sehari-hari)", re.IGNORECASE
)
_BY_YOU_RE = re.compile(
    rf"\b{_YOU}\b|\w(?<!ka)mu\b|\b(?:khusus|spesial|special|sayang|kesayangan|mesra|aku|kupanggil)\b", re.IGNORECASE
)
# "Gimana ceritanya bisa jadi Cici?" asks for something new
_ASKS_WHY_RE = re.compile(
    r"\b(?:kenapa|mengapa|knp|kok|alasan|alasannya|cerita|ceritanya|kisah|asal|awal|awalnya|sejak|arti|artinya|"
    r"makna|maknanya|dari\s+mana|kapan|reaksi|reaksinya|tanggapan|tanggapannya)\b",
    re.IGNORECASE,
)
# "Dia manggil kamu apa?" is about the other direction
_ABOUT_THE_USER_RE = re.compile(
    rf"(?:manggil|panggil)\s*(?:mu|{_YOU})\b|\b{_YOU}\s+(?:\w+\s+){{0,2}}(?:dipanggil|disapa)\b|"
    rf"\b(?:buat|untuk)\s*(?:mu|{_YOU})\b|\bnama(?:mu|\s+{_YOU})\b",
    re.IGNORECASE,
)
_WANTS_TO_KNOW_RE = re.compile(
    r"\b(?:ceritain|ceritakan|kasih\s+ta?h?u|kasi\s+tau|sebutin|sebutkan|penasaran|"
    r"(?:pengen|pengin|pingin|ingin|mau|boleh)\s+ta?h?u)\b",
    re.IGNORECASE,
)
# "Dia tahu kamu punya panggilan itu?"
_GIVEN_CALL_NAME_RE = re.compile(r"\bpanggilan(?:nya)?\s+(?:\w+\s+)?(?:itu|tersebut|tadi)\b", re.IGNORECASE)
_TAG_RE = re.compile(r"(?P<tag>,?\s+(?:ya|yah|kan|ya\s+kan|iya\s+kan|nih|dong|toh))\s*\?+$", re.IGNORECASE)
_SUMS_UP_RE = re.compile(r"^\W*(?:(?:o+h*|wah|hmm+|ah|eh|nah)\W+)*(?:jadi|berarti)\b", re.IGNORECASE)
_PARAGRAPH_RE = re.compile(r"\n{2,}")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|\n")
_NEXT_THOUGHT_RE = re.compile(
    r"\s*(?:[,;]\s*(?:dan|terus|trus|lalu|tapi|nah|btw|jadi)?|\b(?:dan|terus|trus|lalu|tapi|btw)\b)\s*", re.IGNORECASE
)


def _who(people: Sequence[PersonBrief]) -> str:
    names = sorted({n for p in people for n in p.names}, key=len, reverse=True)
    return "|".join([*(rf"(?:si\s+)?{re.escape(n)}" for n in names), _THEM])


def _asked_about(sentence: str, people: Sequence[PersonBrief]) -> Optional[_Detail]:
    """Which detail of a person a question wants to know, or None for any other question."""
    if _ABOUT_THE_USER_RE.search(sentence) or _ASKS_WHY_RE.search(sentence):
        return None
    who = _who(people)
    if _ASKS_CALL_NAME_RE.search(sentence):
        # In "apa dia tahu kamu manggil dia Cici?" the name is already there
        says_the_name = rf"{_CALL}\s+(?:{_THEM}\s+)?(?!{_THEM}\b)(?:{who})\b(?!\s+(?:apa|atau)\b)"
        if _GIVEN_CALL_NAME_RE.search(sentence) or re.search(says_the_name, sentence, re.IGNORECASE):
            return None
        if re.search(r"\blain\b(?!\s*nya)", sentence, re.IGNORECASE) and not re.search(
            r"\b(?:orang|org|yang)\s+lain\b", sentence, re.IGNORECASE
        ):
            return _Detail.ALL_CALL_NAMES
        if _BY_OTHERS_RE.search(sentence):
            return _Detail.COMMON_NAME
        return _Detail.NICKNAME if _BY_YOU_RE.search(sentence) else _Detail.ANY_CALL_NAME
    if _ASKS_NAME_RE.search(sentence):
        return _Detail.FULL_NAME if _FULL_NAME_RE.search(sentence) else _Detail.NAME
    asks_who = (
        rf"\b(?:{who})\s+(?:(?:itu|ini|tuh|sebenarnya|sebenernya)\s+)*siapa(?:mu|\s+{_YOU}|nya\s+{_YOU})?\b|"
        rf"\bsiapa\s+(?:(?:itu|sih|sebenarnya)\s+)*(?:{who})\b|"
        rf"\bhubungan(?:mu|nya|\s+{_YOU}|\s+kalian)\b.*\bapa\b|\bapa\b.*\bhubungan|"
        rf"\b(?:{who})\s+(?:(?:itu|ini|tuh|memang|emang)\s+)*(?:{RELATION_WORDS})(?:mu|\s+{_YOU})\b(?:\W+(?:atau\b.*|ya|kan|bukan))?\W*$"
    )
    return _Detail.RELATIONSHIP if re.search(asks_who, sentence, re.IGNORECASE) else None


def _says_it_right(sentence: str, people: Sequence[PersonBrief]) -> bool:
    """"Jadi Cici itu pacarmu?" repeats what is known instead of asking for it."""
    if re.search(rf"{_WHAT}|\batau\b", sentence, re.IGNORECASE):
        return False
    said = re.search(rf"\b({RELATION_WORDS})(?:mu|\s+{_YOU})\b", sentence, re.IGNORECASE)
    if said is not None and relation_type(said.group(1)) not in {p.relationship for p in people}:
        return False
    return any(mentions(sentence, n) for p in people for n in p.names)


def _as_statement(sentence: str) -> str:
    return re.sub(r"\s*\?+$", ".", sentence)


def _find_question(sentence: str, people: Sequence[PersonBrief]) -> tuple[Optional[_Detail], str]:
    """The detail a sentence asks for, and what is left of it without that question."""
    for match in reversed([m for m in _NEXT_THOUGHT_RE.finditer(sentence) if m.start() > 0]):
        detail = _asked_about(sentence[match.end() :], people)
        if detail is not None:
            head = sentence[: match.start()].rstrip(" ,;")
            stands_alone = len(head.split()) >= 3 and _asked_about(head, people) is None
            return detail, f"{head}." if stands_alone else ""
    return _asked_about(sentence, people), ""


def drop_answered_questions(
    reply: str, people: Sequence[PersonBrief], others: Sequence[PersonBrief] = ()
) -> str:
    """``reply`` without questions about ``people`` whose answer is known.

    ``others`` may be named in the reply, but "dia" does not mean them. Repeating something as
    a question ("jadi dia biasa dipanggil Cinta, ya?") becomes a statement. Returns an empty
    string when the reply was nothing but questions with a known answer.
    """
    if not people:
        return reply
    paragraphs: list[str] = []
    for paragraph in _PARAGRAPH_RE.split(reply.strip()):
        kept: list[str] = []
        for sentence in filter(None, (s.strip() for s in _SENTENCE_END_RE.split(paragraph))):
            is_question = sentence.endswith("?")
            if not is_question and not _WANTS_TO_KNOW_RE.search(sentence):
                kept.append(sentence)
                continue
            if is_question and (_TAG_RE.search(sentence) or _SUMS_UP_RE.match(sentence)):
                if _says_it_right(sentence, people):
                    kept.append(_as_statement(sentence))
                    continue
            detail, rest = _find_question(sentence, people)
            named = [p for p in (*people, *others) if any(mentions(sentence, n) for n in p.names)]
            if detail is None or not all(p._knows(detail) for p in named or people):
                kept.append(sentence)
            elif rest:
                kept.append(rest)
        if kept:
            paragraphs.append(" ".join(kept))
    return "\n\n".join(paragraphs)


_NAME_WORD_RE = re.compile(r"(?<![\w'’\-])[A-Z][a-z]+(?![\w'’\-])")
_SHORTEST_REPAIRED = 5  # "Dina" and "Dita" are both names; "Cintu" is not
# Valid Indonesian words / proper nouns that must never be rewritten into a nearby person name
_REAL_NON_TYPO_WORDS = (
    _FUNCTION_WORDS
    | _ORDINARY_WORDS
    | _EVERYDAY_NAMES
    | frozenset(
        """cina cipta surga bangsa negara negeri daerah pulau pantai gunung sungai danau taman
        bali solo medan bandung jakarta surabaya semarang malang bogor depok bekasi jogja
        jepang korea inggris prancis jerman belanda arab india amerika eropa asia afrika
        australia tiongkok tionghoa melayu padang aceh papua ambon makassar manado palembang
        lampung banten bengkulu jambi riau natuna sumatra kalimantan sulawesi maluku nusa""".split()
    )
)


def _one_letter_off(one: str, other: str) -> bool:
    if one == other or abs(len(one) - len(other)) > 1 or one[0] != other[0]:
        return False
    short, long = sorted((one, other), key=len)
    at = next((i for i, (a, b) in enumerate(zip(short, long)) if a != b), len(short))
    return short[at + (len(short) == len(long)) :] == long[at + 1 :]


def spell_names(reply: str, people: Sequence[PersonBrief], *, said: str = "") -> str:
    """``reply`` with the names of ``people`` written as they are stored.

    "Cintadina Puspita" and "Cintu" become "Cinta Dina Puspita" and "Cinta". A word that also
    stands in ``said``, the conversation so far, or is a valid common Indonesian word stays.
    """
    names = [n for p in people for n in p.names]
    for name in sorted((n for n in names if " " in n), key=len, reverse=True):
        reply = re.sub(rf"(?<!\w){r'[ ]?'.join(map(re.escape, name.split()))}(?!\w)", name, reply, flags=re.IGNORECASE)
    words = {w for n in names for w in n.split() if len(w) >= _SHORTEST_REPAIRED and w.istitle()}
    real = set(_NAME_WORD_RE.findall(said)) | {w for n in names for w in n.split()}

    def _repaired(match: re.Match[str]) -> str:
        word = match.group(0)
        starts_sentence = re.search(r"(?:^|[.!?\n]\s*)[\"'“‘]?$", reply[: match.start()]) is not None
        if word in real or starts_sentence or word.lower() in _REAL_NON_TYPO_WORDS:
            return word
        close = [w for w in words if _one_letter_off(word, w)]
        return close[0] if len(close) == 1 else word

    return _NAME_WORD_RE.sub(_repaired, reply)


def acknowledge(people: Sequence[PersonBrief]) -> str:
    """A plain reply for when nothing else is left of the model's own."""
    sentences = []
    for person in people:
        parts = [f"{person.name} itu {yours(person.relationship)}"] if person.relationship else []
        if person.common_names:
            parts.append(f"biasanya dipanggil {' atau '.join(person.common_names)}")
        if person.nickname:
            parts.append(f"kamu manggil dia {person.nickname}")
        if not parts:
            continue
        if not person.relationship:
            parts[0] = f"{person.name} {parts[0]}" if person.common_names else f"soal {person.name}, {parts[0]}"
        listed = ", ".join(parts[:-1]) + (", dan " if len(parts) > 2 else " dan ") + parts[-1] if len(parts) > 1 else parts[0]
        sentences.append(f"{'Oke, jadi' if not sentences else 'Lalu'} {listed}.")
    return " ".join(sentences)
