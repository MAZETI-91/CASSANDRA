"""Works out who is talking from what is typed (M5.6).

Nobody picks an account. ``ActiveSpeakerContext.handle`` sees every message before
anything is retrieved, generated, or stored, and says whose message it is.

One asymmetry keeps this safe without nagging: moving *away* from a person only removes
access, so a plain "aku Cici" is enough. Whenever the answer is unclear the speaker
becomes unknown, which is the state with the least access.

Text can be typed by anyone. A name in a message is a claim, not a verification. Sharing
a name with somebody the owner told about, or with somebody who was here before, is
therefore a reason to ask and never a reason to assume (M5.6.2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Optional, Sequence

from continual_learning.memory.memory_extractor import (
    _FULL_NAME_PATTERNS,
    _NAME_BLACKLIST,
    _NAME_PATTERNS,
    _PREFERRED_NAME_PATTERNS,
    _clean_extracted_name,
    _is_clean_person_name,
    _split_clauses_with_question_flag,
)
from continual_learning.person_registry import Person, PersonRegistry
from continual_learning.user_profiles import (
    ActiveSpeaker,
    LinkEvidence,
    ProfileError,
    UserProfile,
    name_tokens,
)
from core.identity_signals import (
    EVIDENCE_CONFIDENCE,
    FusedIdentity,
    IdentityEvidence,
    IdentitySignal,
    IdentityState,
    Modality,
    fuse_identity_signals,
)
from core.relationships import relation_type

# ----------------------------------------------------------------------
# Reading claims
# ----------------------------------------------------------------------


class ClaimKind(str, Enum):
    IS = "is"  # "aku Cici"
    IS_NOT = "is_not"  # "aku bukan Aris"
    HANDOVER = "handover"  # "Cici mau ngobrol sama kamu"


@dataclass(frozen=True)
class IdentityClaim:
    kind: ClaimKind
    name: Optional[str] = None
    evidence: IdentityEvidence = IdentityEvidence.NONE
    corrects: bool = False  # the sentence also rejects who CASSANDRA thought it was


_SELF = r"(?:aku|saya|gue|gw|gua)"
_GREETING = r"(?:(?:hai|halo|hi|hello|hey|hei)(?:\s+juga)?\s*[,!.]*\s*)?"
_NAME = r"(?P<name>[A-Za-z]{2,24})(?![\w'\-])"
_PARTICLE = r"(?:nih|ya|yah|lho|loh|kok|deh|dong|sekarang|di\s*sini|lagi|aja|saja)"
# What may follow "aku cici" when the name is written in lowercase. "aku sayang kamu" must
# not count, even when somebody is nicknamed Sayang.
_AFTER_NAME = (
    rf"(?=\s*(?:$|[.,!;)])|\s+(?:{_PARTICLE}|bukan|yang|mau|pengen|ingin|lagi|sedang|baru|habis|"
    r"temannya|temennya|pacarnya|adiknya|kakaknya|istrinya|suaminya|sahabatnya|ibunya|ayahnya)\b)"
)
_RELATION_STEM = r"(?:te?man|temen|pacar|adik|adek|kakak|ibu|ayah|suami|istri|sahabat|sepupu|tunangan)"
_AM_RE = re.compile(
    rf"(?:^|[.!?,;]\s*){_GREETING}(?:(?:ini|bukan|tapi|eh|oh)\s*,?\s*)*{_SELF}"
    rf"(?:\s+(?:ini|adalah|itu|tuh|yang\s+namanya))?\s+{_NAME}{_AFTER_NAME}",
    re.IGNORECASE,
)
# "aku Cinta Dina Puspita": several capitalized words
_AM_FULL_NAME_RE = re.compile(
    rf"(?:^|[.!?,;]\s*)(?i:{_GREETING}(?:(?:ini|bukan|eh|oh|iya)\s*,?\s*)*(?:{_SELF}|ini)(?:\s+(?:ini|adalah|itu))?)\s+"
    r"(?P<name>[A-Z][a-z'\-]+(?:\s+[A-Z][a-z'\-]+){1,3})"
    rf"(?=\s*(?:$|[.,!;)])|\s+(?i:{_PARTICLE}|bukan|yang|mau|{_RELATION_STEM}(?:nya)?)\b)"
)
_GREETS_AS_RE = re.compile(rf"\s*(?:halo|hai|hi|hello|hey|hei)\b.*\b{_SELF}\b", re.IGNORECASE)
_THIS_IS_RE = re.compile(
    rf"(?:^|[.!?,;]\s*){_GREETING}(?:(?:bukan|eh|oh|salah|iya)\s*,?\s*)*(?:ini|sekarang)\s+"
    rf"(?:(?:masih|tetap|udah|sudah|{_SELF}|sama|si)\s+)*{_NAME}"
    rf"(?:\s+(?:{_PARTICLE}|yang\s+(?:ngetik|ngobrol|pakai|pake|ngomong)))*\s*(?=$|[.,!;]|\s+bukan\b)",
    re.IGNORECASE,
)
_HANDOVER_RE = re.compile(
    rf"\b{_NAME}\s+(?:(?:yang|lagi|sekarang|juga)\s+)*"
    r"(?:mau|pengen|pengin|ingin|akan|bakal|bakalan|yang)\s+"
    r"(?:(?:coba|nyoba|nyobain|mencoba)\s+)?"
    r"(?:ngobrol|ngechat|chat|chattan|ngomong|bicara|cerita|curhat|pakai|pake|makai|coba|nyoba|nyobain)"
    r"(?:\s+(?:sama|ama|dengan|ke|langsung|bareng))*\s+"
    r"(?:kamu|kmu|lu|lo|elu|cassandra|aplikasi(?:nya|\s+ini)?|app(?:nya|\s+ini)?)\b",
    re.IGNORECASE,
)
_PASS_OVER_RE = re.compile(
    r"\b(?:gantian|giliran|aku\s+(?:kasih|serahin|oper|pindahin)(?:\s+(?:hp|laptop|keyboard)(?:nya)?)?\s+(?:ke|sama))"
    rf"\s+(?:si\s+)?{_NAME}(?=\s*(?:$|[.,!;]|\s(?:{_PARTICLE}|yang|dulu)\b))",
    re.IGNORECASE,
)
# The other person is not at the keyboard now
_NOT_NOW_RE = re.compile(
    r"\b(?:besok|lusa|nanti|kapan|kapan-kapan|kemarin|tadi|semalam|minggu|bulan|tahun|pernah|"
    r"kalau|kalo|seandainya|andai|misalnya|katanya|bilang)\b",
    re.IGNORECASE,
)
_NOT_SERIOUS_RE = re.compile(
    r"\b(?:kalau|kalo|seandainya|andai|andaikan|misalnya|pura-pura|seolah|seakan|bilang|katanya|"
    r"kata\s+\w+|nulis|ngetik|tulis)\b",
    re.IGNORECASE,
)
_NOT_A_HANDOVER_NAME_RE = re.compile(
    r"\w+nya|besok|nanti|tadi|malam|siang|sore|pagi|hari|minggu|sekarang|habis|abis|pas|kalau|kalo|"
    r"jadi|cuma|cuman|pengen|kadang|terus|emang|memang|boleh|mungkin|semoga|udah|masih|tetap|jangan",
    re.IGNORECASE,
)
_RELATION_WORD_RE = re.compile(
    r"(?:teman|temen|pacar|adik|adek|kakak|ibu|mama|ayah|papa|suami|istri|sahabat|sepupu|tunangan)"
    r"(?:ku|nya)?",
    re.IGNORECASE,
)
_ENDEARMENTS = frozenset({"sayang", "cinta", "beb", "bebeb", "baby", "honey", "dear", "bos", "boss", "bro", "sis"})
_QUOTED_RE = re.compile(r"[\"“”][^\"“”]*[\"“”]")
_CORRECTION_LEAD_RE = re.compile(r"^\s*(?:eh|oh|lho|loh)?[\s,]*(?:bukan|salah|keliru)\b", re.IGNORECASE)


def _display(name: str) -> str:
    """"cici" -> "Cici", leaving names that were typed with capitals alone."""
    return " ".join(w[:1].upper() + w[1:] for w in name.split())


def read_identity_claim(
    text: str,
    *,
    own_names: Sequence[str],
    knows: Callable[[str], bool],
    denied: frozenset[str] = frozenset(),
) -> Optional[IdentityClaim]:
    """Find a statement about who is typing.

    ``own_names`` belong to the current speaker, ``knows`` tells whether a name belongs to
    a person in the registry, and ``denied`` holds words the speaker already said are not
    somebody else.
    """
    own = name_tokens(*own_names)
    plain = re.sub(r"\bcassandra\b\s*[,!]?\s*", "", _QUOTED_RE.sub(" ", text), flags=re.IGNORECASE)
    rejected = _rejects_current(plain, own)
    # "aku Cici, bukan Aris" corrects; on its own ", bukan Aris" may be about anybody
    corrects = rejected or bool(_CORRECTION_LEAD_RE.match(plain)) or any(
        re.search(rf"\bbukan\s+(?:si\s+)?{re.escape(name)}\b", plain, re.IGNORECASE) for name in own
    )

    def claim(name: str, evidence: IdentityEvidence) -> Optional[IdentityClaim]:
        tokens = name_tokens(name)
        if not tokens or tokens & denied:
            return None
        return IdentityClaim(ClaimKind.IS, _display(name), evidence, corrects=corrects)

    # "Ini Cinta Laura" may be about somebody else; "Halo, aku Cinta Laura" is not
    greeted = [
        name_tokens(m.group("name"))
        for m in _AM_FULL_NAME_RE.finditer(plain)
        if _GREETS_AS_RE.match(m.group(0))
    ]

    # 1. Explicit introductions: "namaku Cici", "panggil aku Cici"
    for clause, is_question in _split_clauses_with_question_flag(plain):
        if is_question or _NOT_SERIOUS_RE.search(clause):
            continue
        if re.search(
            r"\b(?:jelas(?:kan|in)|sebut(?:kan|in)|cerita(?:kan|in)|kasih\s+tahu|kasih\s+tau|"
            r"beri\s+tahu|rangkum|ringkas|kamu\s+(?:masih\s+)?(?:ingat|inget|tahu|tau))\b",
            clause,
            re.IGNORECASE,
        ):
            continue
        for patterns, evidence in (
            (_FULL_NAME_PATTERNS, IdentityEvidence.NAME_ONLY),
            (_PREFERRED_NAME_PATTERNS, None),
            (_NAME_PATTERNS[:1], IdentityEvidence.SELF_INTRODUCTION),
            (_NAME_PATTERNS[1:], IdentityEvidence.NAME_ONLY),
        ):
            for pattern in patterns:
                match = pattern.search(clause)
                name = _clean_extracted_name(match.group(1), max_len=60) if match else ""
                if not _is_clean_person_name(name):
                    continue
                if name_tokens(name) & own or knows(name) or name_tokens(name) in greeted:
                    found = claim(name, IdentityEvidence.SELF_INTRODUCTION)
                elif evidence is None:
                    # "panggil aku Bos" is a nickname, unless nobody is known to be talking
                    found = claim(name, IdentityEvidence.SELF_INTRODUCTION) if not own else None
                else:
                    found = claim(name, evidence)
                if found is not None:
                    return found

    # 2. "aku Cinta Dina Puspita"
    for match in _AM_FULL_NAME_RE.finditer(plain):
        name = match.group("name")
        clause_start = max(plain.rfind(c, 0, match.start("name")) for c in ".!?;,") + 1
        if (
            _is_clean_person_name(name)
            and not _NOT_SERIOUS_RE.search(plain[clause_start : match.start("name")])
            and not plain[match.end() :].lstrip().startswith("?")
        ):
            is_clear = bool(name_tokens(name) & own) or knows(name) or name_tokens(name) in greeted
            found = claim(
                name, IdentityEvidence.SELF_INTRODUCTION if is_clear else IdentityEvidence.NAME_ONLY
            )
            if found is not None:
                return found

    # 3. "aku cici", "ini Cici": known names only, because "aku capek" looks the same
    for pattern in (_AM_RE, _THIS_IS_RE):
        for match in pattern.finditer(plain):
            name = match.group("name")
            clause_start = max(plain.rfind(c, 0, match.start("name")) for c in ".!?;,") + 1
            if name.lower() in _NAME_BLACKLIST or _NOT_SERIOUS_RE.search(
                plain[clause_start : match.start("name")]
            ):
                continue
            rest = plain[match.end() :].lstrip(" .!")
            if rest.startswith("?"):
                continue
            if name.islower() and name in _ENDEARMENTS:
                continue
            if name_tokens(name) & own or knows(name):
                found = claim(name, IdentityEvidence.SELF_INTRODUCTION)
            elif name[0].isupper() and pattern is _THIS_IS_RE and len(plain.split()) <= 4:
                found = claim(name, IdentityEvidence.NAME_ONLY)
            else:
                found = None
            if found is not None:
                return found

    # 4. "aku bukan Aris"
    if rejected:
        return IdentityClaim(ClaimKind.IS_NOT, corrects=True)

    # 5. Somebody else is about to type
    for pattern in (_HANDOVER_RE, _PASS_OVER_RE):
        for match in pattern.finditer(plain):
            sentence = re.split(r"[.!?]", plain[: match.start()])[-1] + match.group(0)
            if _NOT_NOW_RE.search(sentence):
                continue
            name = match.group("name")
            if _RELATION_WORD_RE.fullmatch(name):
                return IdentityClaim(ClaimKind.HANDOVER, None, IdentityEvidence.HANDOVER)
            tokens = name_tokens(name)
            if tokens & own or tokens & denied or not tokens:
                continue
            if knows(name) or (
                name[0].isupper()
                and _is_clean_person_name(name)
                and not _NOT_A_HANDOVER_NAME_RE.fullmatch(name)
            ):
                return IdentityClaim(ClaimKind.HANDOVER, _display(name), IdentityEvidence.HANDOVER)
    return None


def _rejects_current(text: str, own: set[str]) -> bool:
    return any(
        re.search(
            rf"(?:\b(?:{_SELF}|ini)\s+(?:(?:ini|tuh|itu)\s+)?bukan(?:lah)?|^\s*bukan)\s+(?:si\s+)?"
            rf"{re.escape(name)}\b(?!\s+yang)",
            text,
            re.IGNORECASE,
        )
        for name in own
    )


def names_someone_else(text: str, memory_manager: Any) -> bool:
    """True when ``text`` says its author is not the person whose space is active."""
    registry = PersonRegistry(memory_manager)
    people = registry.people()
    own = _names_of(memory_manager.active_speaker, people)
    claim = read_identity_claim(
        text, own_names=own, knows=lambda name: bool(registry.find(name, people))
    )
    if claim is None:
        return False
    if claim.kind is ClaimKind.IS:
        return bool(own) and not name_tokens(claim.name) & name_tokens(*own)
    return True


def _names_of(speaker: ActiveSpeaker, people: Sequence[Person]) -> tuple[str, ...]:
    """Every name the current speaker answers to."""
    if speaker.has_record:
        for person in people:
            if person.profile is not None and person.profile.profile_id == speaker.profile_id:
                # The display name of an owner who never gave a name is only a placeholder
                return person.names if person.profile.known_names else person.aliases
    return (speaker.name,) if speaker.name else ()


# ----------------------------------------------------------------------
# Deciding
# ----------------------------------------------------------------------

YES_RE = re.compile(
    r"^\s*(?:iya|ya|yap|yup|yoi|he'?eh|betul|bener|benar|boleh|oke|ok|okay|sip|yes|tentu|silakan|silahkan)"
    r"(?:\s+(?:iya|ya|dong|kok|nih|boleh|betul|bener|benar|banget|aja|saja|sih|deh|silakan|gapapa|itu\s+aku|"
    r"aku|juga|kak))*(?P<rest>\s*(?:$|[,.!]).*)",
    re.IGNORECASE | re.DOTALL,
)
NO_RE = re.compile(
    r"^\s*(?:bukan|nggak|gak|ga|enggak|engga|tidak|jangan|no|belum|nope)\b(?P<rest>.*)",
    re.IGNORECASE | re.DOTALL,
)
_STARTS_WITH_YES_RE = re.compile(
    r"^\s*(?:iya|ya|yap|yup|yoi|betul|bener|benar|oke|ok)\b", re.IGNORECASE
)
_RESERVATION_RE = re.compile(r"\b(?:tapi|jangan|asal|kecuali|nggak|gak|tidak)\b", re.IGNORECASE)
_BARE_NAME_RE = re.compile(
    rf"^\s*{_GREETING}(?:(?:{_SELF}|ini|nama(?:ku|\s+(?:saya|aku))|panggil\s+(?:aja|saja|aku))\s+)*"
    rf"(?P<name>[A-Za-z][A-Za-z'\-]{{1,23}}(?:\s+(?!{_PARTICLE}\b)[A-Z][A-Za-z'\-]{{1,23}}){{0,3}})(?:\s+{_PARTICLE})*\s*[.!]*\s*$",
    re.IGNORECASE,
)
_NOT_AN_ANSWER = frozenset(
    """tamu teman temen temannya temennya rahasia anonim anon orang lain seseorang siapa aja saja
    oke ok iya ya hai halo hi hello nggak gak tidak bukan skip lewat apa kenapa kok hmm hm hehe haha
    wkwk makasih terima kasih lanjut udah sudah nanti males malas bebas terserah test tes""".split()
)


_RETURNS_RE = re.compile(
    r"\blagi\b(?=\s*(?:$|[.,!]|nih\b|ya\b))|\b(?:balik|kembali|yang\s+(?:tadi|dulu|kemarin|itu))\b",
    re.IGNORECASE,
)
_ALLOWS_MEMORY_RE = re.compile(
    r"\b(?:boleh|silakan|silahkan|tolong)\b[^.?!]{0,25}\b(?:ingat|inget|mengingat|simpan|menyimpan|catat)\b"
    r"[^.?!]{0,20}\b(?:obrolan|percakapan|chat|aku|saya|ceritaku)\w*",
    re.IGNORECASE,
)
_CALL_ME_RE = re.compile(
    rf"\b(?:panggil|panggilannya|dipanggil)\s+(?:{_SELF}\s+)?(?:aja\s+|saja\s+)?(?P<name>[A-Za-z][A-Za-z'\-]{{1,23}})",
    re.IGNORECASE,
)
_ANY_NAME_RE = re.compile(r"\b(?:terserah|bebas|dua-duanya|keduanya|sama\s+aja|apa\s+aja)\b", re.IGNORECASE)
_INTRODUCTION_WORDS = frozenset(
    """halo hai hi hello hey hei aku saya gue gw gua nama namaku namanya ini adalah kenalin
    kenalkan perkenalkan panggil panggilan biasa dipanggil cassandra salam kenal lagi nih ya yah
    juga di sini dong kok lho loh eh oh sekarang si yang iya bukan itu benar bener betul memang emang""".split()
)


def _says_to_be_somebody_else(text: str, names: Sequence[str]) -> bool:
    """"Aku Cici yang lain", "bukan Cici yang itu", "kita belum pernah ngobrol"."""
    name = "|".join(re.escape(n) for n in name_tokens(*names)) or r"(?!)"
    return "?" not in text and re.search(
        rf"\b(?:{name})\s+yang\s+(?:lain|beda|berbeda)\b"
        rf"|\bbukan\s+(?:si\s+)?(?:{name})\s+yang\s+(?:itu|kamu|tadi|kemarin|dulu)\b"
        r"|\bkita\s+(?:belum|nggak|gak|ga|tidak)\s+pernah\s+(?:ngobrol|ketemu)\b",
        text, re.IGNORECASE,
    ) is not None


def is_bare_introduction(text: str, *names: str) -> bool:
    """"Halo, aku Cici, pacarnya Aris" needs no answer besides a welcome."""
    if "?" in text:
        return False
    rest = [
        w
        for w in re.findall(r"[a-z'\-]+", text.lower())
        if w not in _INTRODUCTION_WORDS and w not in name_tokens(*names)
    ]
    return not rest or relation_type(re.sub(r"nya$", "", " ".join(rest))) is not None


_CONSENT_GIVEN = "Oke, mulai sekarang aku ingat obrolan kita."


class _Expect(str, Enum):
    ARRIVAL = "arrival"  # somebody was announced and may type the next message
    PERSON = "person"  # asked "Ini Cici yang sedang ngobrol denganku, ya?"
    NAME = "name"  # asked who is talking
    MATCH = "match"  # asked whether they are somebody CASSANDRA already knows of
    CALLING_NAME = "calling_name"  # asked what to call them
    CONSENT = "consent"  # asked whether this person may be remembered
    LAST_MESSAGE = "last_message"  # asked whether the previous message was theirs too


@dataclass(frozen=True)
class _Pending:
    expect: _Expect
    name: Optional[str] = None
    held: Optional[str] = None  # the message that had to wait for the answer
    signals: tuple[IdentitySignal, ...] = ()
    person: Optional[Person] = None  # who they may be
    options: tuple[str, ...] = ()  # what to call them
    is_new: bool = False  # they said they are not the person of that name


@dataclass(frozen=True)
class SpeakerDecision:
    """What to do with one message.

    ``reply`` answers it locally, without the model. Otherwise ``message`` goes to the
    model as something ``speaker`` said; it differs from the typed text when an earlier
    message had to wait until it was clear who wrote it.
    """

    speaker: ActiveSpeaker
    message: str
    reply: Optional[str] = None
    takes_held_message: bool = False  # the held message belongs to ``speaker``
    corrects: bool = False  # CASSANDRA had the wrong person until now
    consent: bool = False
    previous_message_is_theirs: bool = False
    same_person: bool = False  # only their name or record changed, not who is typing


class IdentityResolver:
    """Turns a claimed name into a person, with the confidence it deserves."""

    def __init__(self, registry: PersonRegistry) -> None:
        self._registry = registry

    def resolve(
        self, name: str, evidence: IdentityEvidence, earlier: Sequence[IdentitySignal] = ()
    ) -> tuple[FusedIdentity, list[Person]]:
        people = list(self._registry.recognize(name).certain)
        keys = [p.key for p in people] or [name.lower()]
        signals = [
            IdentitySignal(Modality.TEXT, key, EVIDENCE_CONFIDENCE[evidence]) for key in keys
        ]
        return fuse_identity_signals([*signals, *earlier]), people


class ActiveSpeakerContext:
    """Remembers who is talking between messages. Starts as the device owner."""

    def __init__(self, registry: PersonRegistry) -> None:
        self._registry = registry
        self._profiles = registry.profiles
        self._resolver = IdentityResolver(registry)
        self._met: set[str] = set()  # people who talked since the app was opened
        self._speaker = self.owner_speaker(IdentityEvidence.LAUNCH)
        self._pending: Optional[_Pending] = None
        self._denied: frozenset[str] = frozenset()
        self._asked_consent: set[str] = set()

    @property
    def speaker(self) -> ActiveSpeaker:
        return self._speaker

    @property
    def is_uncertain(self) -> bool:
        """True while somebody else may be at the keyboard already."""
        return self._pending is not None and self._pending.expect in (
            _Expect.ARRIVAL, _Expect.PERSON, _Expect.NAME
        )

    @property
    def held_message(self) -> Optional[str]:
        """A typed message that waits until it is clear whose it is."""
        return self._pending.held if self._pending else None

    def start_unidentified(self) -> ActiveSpeaker:
        """For automated runs, which must neither read nor write anybody's memory."""
        self._pending = None
        return self._become(ActiveSpeaker.unknown())

    def owner_speaker(self, evidence: IdentityEvidence) -> ActiveSpeaker:
        return self._registry.speaker_for(self._registry.owner(), evidence)

    def confirm_owner(self) -> ActiveSpeaker:
        """The owner used their button, which no message can imitate."""
        self._pending = None
        return self._become(self.owner_speaker(IdentityEvidence.DEVICE_CONFIRMATION))

    def remember_speaker(self) -> ActiveSpeaker:
        """The current speaker agreed to have a memory space."""
        return self._become(self._registry.register(self._speaker))

    @property
    def should_ask_consent(self) -> bool:
        """Once per person, and only when nothing else is being asked."""
        return (
            self._pending is None
            and self._speaker.profile_id not in self._asked_consent
            and self._registry.may_ask_to_remember(self._speaker)
        )

    def consent_question(self) -> Optional[str]:
        speaker = self._speaker
        if not self.should_ask_consent:
            return None
        self._asked_consent.add(speaker.profile_id)
        self._pending = _Pending(_Expect.CONSENT)
        owner = self._registry.owner().name
        return (
            f"{speaker.name}, boleh aku mengingat isi obrolan kita supaya nanti bisa nyambung lagi? "
            f"Catatannya hanya ada di komputer ini, dan {owner} sebagai pemiliknya bisa melihat "
            "serta menghapusnya. Kalau tidak, yang kucatat cuma namamu, waktu ngobrol, topik "
            f"umumnya, dan hubunganmu dengan {owner} kalau kamu menyebutnya."
        )

    def ask_about_last_message(self, held: Optional[str] = None) -> str:
        """After a correction: does the message just before it belong to this speaker too?

        ``held`` is what came with the correction and is answered afterwards.
        """
        self._pending = _Pending(_Expect.LAST_MESSAGE, held=held)
        hello = f"Oke, {self._speaker.name}." if self._speaker.name else "Oke."
        return f"{hello} Pesan tepat sebelum ini juga kamu yang ketik?"

    # ------------------------------------------------------------------

    def handle(self, message: str) -> SpeakerDecision:
        before, pending = self._speaker, self._pending
        self._pending = None
        decision = self._decide(message, pending)
        answered_about_self = pending is not None and pending.expect in (
            _Expect.MATCH, _Expect.CALLING_NAME, _Expect.CONSENT
        )
        same_person = (
            not before.is_owner
            and not self._speaker.is_owner
            and (
                before.is_unknown
                or answered_about_self
                or (before.has_record and before.profile_id == self._speaker.profile_id)
            )
        )
        return replace(decision, speaker=self._speaker, same_person=same_person)

    def _decide(self, message: str, pending: Optional[_Pending]) -> SpeakerDecision:
        speaker = self._speaker
        if speaker.has_record and not speaker.is_owner:
            if _says_to_be_somebody_else(message, (speaker.name or "",)):
                return self._ask_full_name(speaker.name or "", message)
            if (
                pending is None
                and not speaker.is_remembered
                and "?" not in message
                and _ALLOWS_MEMORY_RE.search(message)
                and not _RESERVATION_RE.search(message)
            ):
                return SpeakerDecision(speaker, message, reply=_CONSENT_GIVEN, consent=True)
        people = self._registry.people()
        own = _names_of(speaker, people)
        claim = read_identity_claim(
            message,
            own_names=own,
            knows=lambda name: bool(self._registry.find(name, people)),
            denied=self._denied,
        )
        if claim is not None:
            return replace(self._apply(claim, message, pending, own), corrects=claim.corrects)
        if pending is not None:
            return self._answer(pending, message)
        return SpeakerDecision(speaker, message)

    def _become(self, speaker: ActiveSpeaker) -> ActiveSpeaker:
        if speaker.profile_id != self._speaker.profile_id or speaker.name != self._speaker.name:
            self._denied = frozenset()
        self._speaker = speaker
        if speaker.has_record:
            self._met.add(speaker.profile_id)
        return speaker

    def _ask(self, pending: _Pending, reply: str, message: str) -> SpeakerDecision:
        self._pending = pending
        return SpeakerDecision(self._speaker, message, reply=reply)

    def _ask_person(
        self, name: str, message: str, signals: Sequence[IdentitySignal]
    ) -> SpeakerDecision:
        return self._ask(
            _Pending(_Expect.PERSON, name=name, held=message, signals=tuple(signals)),
            f"Ini {name} yang sedang ngobrol denganku, ya?",
            message,
        )

    def _release(
        self, pending: Optional[_Pending], message: str, *, adds_content: bool = False
    ) -> SpeakerDecision:
        """Continue as the current speaker, answering the message that had to wait."""
        held = pending.held if pending else None
        if held is None:
            return SpeakerDecision(self._speaker, message)
        return SpeakerDecision(
            self._speaker,
            f"{held.rstrip()}\n{message}" if adds_content else held,
            takes_held_message=True,
        )

    def _identify(
        self,
        name: str,
        evidence: IdentityEvidence,
        message: str,
        pending: Optional[_Pending],
        *,
        adds_content: bool = False,
        chosen: bool = False,
    ) -> SpeakerDecision:
        """Find out who ``name`` is. ``chosen`` answers "Budi Santoso atau Budi Hartono?"."""
        held = pending.held if pending else None
        waiting = held or message
        found = self._registry.recognize(name, exact=chosen)
        if len(found.certain) > 1 or (chosen and not found.certain and found.maybe):
            if chosen:  # still the same name, so nobody's notes are opened
                self._become(
                    self._registry.unstored_speaker(name, evidence, IdentityState.CONFLICTING)
                )
                return self._release(pending, message, adds_content=adds_content)
            options = list(dict.fromkeys(p.name for p in found.certain[:3]))
            self._become(replace(ActiveSpeaker.unknown(), state=IdentityState.CONFLICTING))
            return self._ask(
                _Pending(_Expect.NAME, held=waiting, person=found.certain[0]),
                f"Aku kenal lebih dari satu {name}. "
                + (f"Ini {' atau '.join(options)}?" if len(options) > 1 else "Siapa nama lengkapmu?"),
                message,
            )
        identity, _people = self._resolver.resolve(name, evidence, pending.signals if pending else ())
        if identity.state is not IdentityState.IDENTIFIED:
            return self._ask_person(
                name, waiting, [IdentitySignal(Modality.TEXT, name.lower(), identity.confidence)]
            )
        person = next(iter((*found.certain, *found.maybe)), None)
        if person is not None and person in found.certain and self._is_enough_for(
            person, evidence, waiting, chosen
        ):
            self._become(self._registry.speaker_for(person, evidence))
            return self._release(pending, message, adds_content=adds_content)
        if person is None and len(found.contacts) == 1:
            person = found.contacts[0]
        elif person is None and len(found.contacts) > 1 and not chosen:
            self._become(replace(ActiveSpeaker.unknown(), state=IdentityState.CONFLICTING))
            return self._ask(
                _Pending(_Expect.NAME, name=name, held=waiting, person=found.contacts[0]),
                f"Aku punya catatan bahwa {self._registry.owner().name} mengenal lebih dari satu orang "
                f"bernama {name}. Supaya tidak tertukar, siapa nama lengkapmu?",
                message,
            )
        if person is None:
            return self._welcome(
                self._introduce(name, evidence), waiting if held else message,
                adds=message if held and adds_content else "", was_held=held is not None,
            )
        self._become(self._registry.unstored_speaker(name, evidence))
        return self._ask(
            _Pending(
                _Expect.MATCH, name=name, person=person,
                held=f"{held}\n{message}" if held and adds_content else waiting,
            ),
            self._match_question(name, person),
            message,
        )

    def _is_enough_for(
        self, person: Person, evidence: IdentityEvidence, message: str, chosen: bool
    ) -> bool:
        """Whether a fitting name may open this person's notes without another question."""
        return (
            person.is_owner
            or chosen
            or person.key in self._met
            or evidence is IdentityEvidence.CONFIRMED_IN_CHAT
            or _RETURNS_RE.search(message) is not None
            or (person.profile is not None and not person.profile.is_active)
        )

    def _match_question(self, name: str, person: Person) -> str:
        owner = self._registry.owner().name
        if person.is_owner:
            return f"Apa kamu {person.name} yang punya perangkat ini?"
        if person.profile is not None:
            return f"Apa kamu {person.name} yang pernah ngobrol denganku sebelumnya?"
        said = name_tokens(name)
        # Only names they gave themself, so that a guess does not reveal anybody's full name
        shown = next((n for n in person.names if name_tokens(n) <= said), name)
        other = next((n for n in person.names if not name_tokens(n) & said), None)
        if len(said) > 1 and other:
            return (
                f"Oh, kamu {name}? Aku punya catatan bahwa {owner} mengenal seseorang bernama "
                f"{shown} dan memanggilnya {other}. Apa benar kamu orang yang sama?"
            )
        return (
            f"Aku punya catatan bahwa {owner} mengenal seseorang bernama {shown}. "
            "Apa benar itu kamu?"
        )

    def _introduce(self, name: str, evidence: IdentityEvidence) -> UserProfile:
        return self._profiles.introduce(
            name, evidence=evidence, confidence=EVIDENCE_CONFIDENCE[evidence]
        )

    def _ask_full_name(self, name: str, message: str) -> SpeakerDecision:
        self._become(
            self._registry.unstored_speaker(name, IdentityEvidence.SELF_INTRODUCTION)
        )
        return self._ask(
            _Pending(_Expect.NAME, name=name, is_new=True),
            "Oh, maaf, berarti kita baru kenalan. Supaya catatannya tidak tertukar, siapa nama "
            "lengkapmu?",
            message,
        )

    def _welcome(
        self,
        profile: UserProfile,
        message: str,
        *,
        adds: str = "",
        was_held: bool = False,
        aliases: Sequence[str] = (),
        matched: bool = False,
    ) -> SpeakerDecision:
        """Somebody has a record now. Settle what to call them, then go on."""
        self._become(ActiveSpeaker.of(profile, IdentityEvidence(profile.identity_evidence)))
        held = f"{message.rstrip()}\n{adds}" if adds else message
        first = profile.display_name.split()[0]
        options = tuple(dict.fromkeys((*aliases, first)))
        hello = "Senang kenalan langsung denganmu" if matched else "Salam kenal"
        if len(options) > 1 or " " in profile.display_name:
            question = (
                f"{hello}! Aku panggil kamu {' atau '.join(options[:3])} nih, mana yang lebih nyaman?"
                if len(options) > 1
                else f"{hello}, {profile.display_name}! Enaknya aku panggil kamu apa, {first} saja?"
            )
            return self._ask(
                _Pending(_Expect.CALLING_NAME, held=held, options=options), question, message
            )
        if matched and is_bare_introduction(
            held, *profile.known_names, self._registry.owner().name
        ):
            return self._say(f"{hello}, {profile.display_name}.", held)
        return SpeakerDecision(self._speaker, held, takes_held_message=was_held)

    def _say(self, text: str, message: str) -> SpeakerDecision:
        """Answer locally, together with the question about remembering when it is due."""
        question = self.consent_question()
        return SpeakerDecision(
            self._speaker, message, reply=f"{text} {question}" if question else text
        )

    def _apply(
        self,
        claim: IdentityClaim,
        message: str,
        pending: Optional[_Pending],
        own: Sequence[str],
    ) -> SpeakerDecision:
        if claim.kind is ClaimKind.IS_NOT:
            held = pending.held if pending else None
            self._become(ActiveSpeaker.unknown())
            return self._ask(
                _Pending(_Expect.NAME, held=held), f"Oh, maaf. {self._who_question()}", message
            )
        if claim.kind is ClaimKind.HANDOVER:
            if claim.name is None:
                self._become(ActiveSpeaker.unknown())
                return self._ask(
                    _Pending(_Expect.NAME), f"Boleh. {self._who_question()}", message
                )
            identity, people = self._resolver.resolve(claim.name, claim.evidence)
            key = people[0].key if len(people) == 1 else claim.name.lower()
            signal = IdentitySignal(Modality.TEXT, key, identity.confidence)
            return self._ask(
                _Pending(_Expect.ARRIVAL, name=claim.name, signals=(signal,)),
                f"Boleh. {claim.name}, silakan ketik langsung di sini, ya.",
                message,
            )

        name = claim.name or ""
        if name_tokens(name) & name_tokens(*own):
            if pending is not None and pending.expect in (
                _Expect.LAST_MESSAGE, _Expect.MATCH, _Expect.CALLING_NAME
            ):
                return self._answer(pending, message)  # "iya, itu aku, Cici"
            if pending is not None and pending.name:  # "bukan, ini masih Aris"
                self._denied |= name_tokens(pending.name)
            return self._release(pending, message)
        if self._speaker.is_owner and not own:
            return SpeakerDecision(self._speaker, message)  # the owner gives their first name
        evidence = claim.evidence
        if self._speaker.is_unknown and evidence is IdentityEvidence.NAME_ONLY:
            evidence = IdentityEvidence.SELF_INTRODUCTION  # nobody else's identity is at stake
        if pending is not None and pending.expect in (_Expect.MATCH, _Expect.CALLING_NAME):
            pending = None  # they gave another name than the one in question
        if pending is not None and pending.expect is _Expect.NAME and (
            pending.is_new or pending.person is not None
        ):
            return self._take_name(name, message, pending)
        return self._identify(name, evidence, message, pending)

    def _who_question(self) -> str:
        return (
            "Aku lagi ngobrol sama siapa, ya? Tidak dijawab juga tidak apa-apa. Yang kucatat untuk "
            f"{self._registry.owner().name} cuma waktu ngobrol dan topik umumnya."
        )

    def _take_name(self, name: str, message: str, pending: _Pending) -> SpeakerDecision:
        """The name somebody gave when asked for it."""
        evidence = IdentityEvidence.SELF_INTRODUCTION
        if pending.is_new:
            return self._welcome(self._introduce(name, evidence), message)
        return self._identify(
            name, evidence, message, pending, chosen=pending.person is not None
        )

    def _answer(self, pending: _Pending, message: str) -> SpeakerDecision:
        yes, no = YES_RE.match(message), NO_RE.match(message)
        rest = ((yes or no).group("rest") if (yes or no) else "").strip(" ,.!")

        if pending.expect is _Expect.ARRIVAL:
            return self._ask_person(pending.name or "", message, pending.signals)

        if pending.expect is _Expect.PERSON:
            if yes:
                return self._identify(
                    pending.name or "", IdentityEvidence.CONFIRMED_IN_CHAT,
                    rest or message, pending, adds_content=bool(rest),
                )
            if no:
                self._denied |= name_tokens(pending.name)
                return self._release(pending, rest or message, adds_content=bool(rest))
            self._become(ActiveSpeaker.unknown())
            return self._release(pending, message, adds_content=True)

        if pending.expect is _Expect.NAME:
            match = _BARE_NAME_RE.match(message)
            name = match.group("name") if match else ""
            if name and not {w.lower() for w in name.split()} & (_NOT_AN_ANSWER | _NAME_BLACKLIST):
                decision = self._take_name(_display(name), message, pending)
                if decision.reply is None and not decision.takes_held_message:
                    decision = replace(decision, message=f"Ini {_display(name)}.")
                return decision
            if pending.is_new:  # a person of their own, although the name is taken
                return self._welcome(
                    self._introduce(pending.name or "", IdentityEvidence.SELF_INTRODUCTION), message
                )
            return self._release(pending, message, adds_content=True)

        if pending.expect is _Expect.MATCH:
            return self._answer_match(pending, message, bool(yes), bool(no), rest)

        if pending.expect is _Expect.CALLING_NAME:
            return self._answer_calling_name(pending, message)

        if pending.expect is _Expect.CONSENT and (yes or no):
            agreed = bool(yes) and not _RESERVATION_RE.search(rest)
            if not agreed:
                self._profiles.set_consent(self._speaker.profile_id, agreed=False)
            if rest:
                return SpeakerDecision(self._speaker, message, consent=agreed)
            return SpeakerDecision(
                self._speaker, message, consent=agreed,
                reply=_CONSENT_GIVEN if agreed else "Oke, isi obrolan ini tidak kusimpan. Kita lanjut saja.",
            )

        if pending.expect is _Expect.LAST_MESSAGE:
            theirs = bool(_STARTS_WITH_YES_RE.match(message)) and not _RESERVATION_RE.search(message)
            if pending.held is None and (yes or no) and not rest:
                reply = "Oke, sudah kubetulkan. Lanjut, ya." if theirs else "Oke, kalau begitu kubiarkan."
                decision = SpeakerDecision(self._speaker, message, reply=reply)
            else:
                plain_answer = bool(yes or no) and not rest
                decision = self._release(pending, message, adds_content=not plain_answer)
            return replace(decision, previous_message_is_theirs=theirs)
        return SpeakerDecision(self._speaker, message)

    def _answer_match(
        self, pending: _Pending, message: str, yes: bool, no: bool, rest: str
    ) -> SpeakerDecision:
        """"Apa benar kamu orang yang sama?" Only a clear yes connects the two."""
        person, name, held = pending.person, pending.name or "", pending.held or message
        assert person is not None
        if _says_to_be_somebody_else(message, (name,)):
            yes, no, rest = False, True, ""
        evidence = IdentityEvidence.CONFIRMED_IN_CHAT if yes else IdentityEvidence.SELF_INTRODUCTION
        # "Iya, aku Cici" answers the question and says nothing more
        more = "" if is_bare_introduction(rest, *person.names, name) else rest
        if person.profile is not None:
            if yes:
                profile = person.profile
                if not person.is_owner and not profile.full_name and " " in name:
                    profile = self._profiles.set_full_name(profile.profile_id, name)
                self._become(self._registry.speaker_for(replace(person, profile=profile), evidence))
                if not more and is_bare_introduction(held, *person.names, name, self._registry.owner().name):
                    return self._say(f"Senang bertemu lagi, {self._speaker.name}!", held)
                return self._release(pending, more, adds_content=bool(more))
            if no:
                if name_tokens(name) in [name_tokens(n) for n in person.names]:
                    return self._ask_full_name(name, message)
                return self._welcome(self._introduce(name, evidence), held, adds=more, was_held=True)
            self._become(self._registry.unstored_speaker(name, evidence, IdentityState.CONFLICTING))
            return self._release(pending, message, adds_content=True)

        profile = self._introduce(name, evidence)
        if yes:
            profile = self._profiles.link_known_person(
                profile.profile_id, person.known_person_id or "", LinkEvidence.SELF
            )
        elif no:
            profile = self._profiles.mark_distinct(profile.profile_id, [person.known_person_id or ""])
        said = name_tokens(name)
        aliases = [n for n in person.names if len(said) > 1 and not name_tokens(n) & said] if yes else []
        return self._welcome(
            profile, held, adds=more if yes or no else message, was_held=True,
            aliases=aliases, matched=yes,
        )

    def _answer_calling_name(self, pending: _Pending, message: str) -> SpeakerDecision:
        clause = re.split(r"[.!?\n]", message.strip(), maxsplit=1)
        words = name_tokens(clause[0])
        called = _CALL_ME_RE.search(clause[0])
        bare = _BARE_NAME_RE.match(clause[0])
        name = next((o for o in pending.options if name_tokens(o) <= words), None)
        match = called or bare
        given = match.group("name") if match else ""
        if {w.lower() for w in given.split()} & (_NOT_AN_ANSWER | _NAME_BLACKLIST):
            given = ""
        own = name_tokens(*_names_of(self._speaker, self._registry.people()))
        if given and (name is None or name_tokens(name) < name_tokens(given) <= own):
            name = _display(given)  # "Cinta Laura aja" is more than the suggested "Cinta"
        answered = name is not None or _ANY_NAME_RE.search(clause[0]) or YES_RE.match(clause[0])
        try:
            profile = self._profiles.set_calling_name(
                self._speaker.profile_id, name or pending.options[0]
            )
        except ProfileError:  # for example the owner's name
            profile = self._profiles.set_calling_name(self._speaker.profile_id, pending.options[0])
        self._become(ActiveSpeaker.of(profile, self._speaker.evidence))
        more = (clause[1].strip() if len(clause) > 1 else "") if answered else message
        held = pending.held or ""
        if not more and is_bare_introduction(
            held, *profile.known_names, *pending.options, self._registry.owner().name
        ):
            return self._say(f"Oke, aku panggil {profile.display_name}.", held)
        return self._release(pending, more, adds_content=bool(more))
