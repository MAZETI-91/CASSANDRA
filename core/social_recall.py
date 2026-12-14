"""What is noted about a conversation with somebody else, and how the owner hears of it (M5.6.2).

The first half decides what a message leaves in the log of a visit: general topics always,
sentences only for people who agreed to be remembered, and nothing at all after "jangan
bilang Aris".

The second half answers the owner without the model. Every sentence is built from stored
rows, so it cannot invent a conversation, and it says what an identity rests on. It also
takes the owner's answer about a relationship that somebody claimed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Optional, Sequence

from continual_learning.memory.memory_extractor import _NAME_BLACKLIST
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.person_registry import Person, PersonRegistry
from continual_learning.social_memory import RelationshipState, RelationshipStatus, SocialMemory
from continual_learning.user_profiles import ConsentState, LinkEvidence, Visit, name_tokens
from core.relationships import (
    OwnerStatement,
    read_owner_statement,
    relation_type,
    yours,
)
from core.speaker_identity import NO_RE, YES_RE, is_bare_introduction

# ----------------------------------------------------------------------
# Noting
# ----------------------------------------------------------------------

PERSONAL_TOPIC = "cerita pribadi"

_TOPICS: tuple[tuple[str, str], ...] = (
    ("kuliah atau sekolah", r"kuliah|kampus|dosen|skripsi|tugas|ujian|sekolah|semester|jurusan|kelas"),
    ("pekerjaan", r"kerja|kerjaan|kantor|bos|meeting|rapat|magang|proyek|klien|lembur"),
    ("makanan", r"masak|makan|makanan|resep|rendang|kopi|kue|jajan|kuliner|restoran|kafe|warung"),
    ("perjalanan", r"liburan|jalan-jalan|pantai|gunung|wisata|traveling|travelling|tiket|hotel"),
    ("musik", r"musik|lagu|konser|gitar|piano|band|nyanyi"),
    ("film atau bacaan", r"film|serial|drama|anime|novel|buku|bioskop|komik"),
    ("permainan", r"game|gim|ngegame|valorant|mobile\s+legend\w*"),
    ("olahraga", r"olahraga|futsal|bola|badminton|lari|gym|renang|sepeda"),
    ("hobi", r"lukis\w*|melukis|gambar|menggambar|fotografi|menjahit|berkebun|hobi\w*"),
    ("teknologi", r"laptop|komputer|coding|program\w*|aplikasi|hp|internet|server"),
    ("hewan peliharaan", r"kucing|anjing|kelinci|hamster|peliharaan"),
    ("belanja", r"belanja|diskon|beli|sepatu|baju|promo"),
)
_PERSONAL_RE = re.compile(
    r"\b(?:sakit|demam|dokter|rumah\s+sakit|obat|hamil|penyakit|operasi|periksa|sedih|nangis|menangis|"
    r"depresi|stres|stress|cemas|takut|trauma|putus\s+asa|kesepian|marah|berantem|bertengkar|selingkuh|"
    r"pacar\w*|mantan\w*|gebetan|naksir|cinta|putus|cerai|utang|hutang|gaji|pinjam\s+uang|cicilan|agama|"
    r"politik|dipecat|di-?phk|rahasia)\b",
    re.IGNORECASE,
)
_KEEP_QUIET_RE = re.compile(
    r"\b(?:jangan|jgn|nggak\s+usah|gak\s+usah|ga\s+usah|tolong\s+jangan)\s+(?:sampai\s+|sampe\s+|di|ikut\s+)?"
    r"(?:bilang|cerita|kasih\s*ta[hu]+|kasi\s*tau|sampaikan|bocor|sebar|catat|simpan|ingat)\w*"
    r"|\b(?:ini|itu|yang\s+(?:tadi|barusan))\s+rahasia\b|\brahasia(?:in|kan)?\s+(?:ya|yah|dong|kita|berdua)\b"
    r"|\bantara\s+kita\b",
    re.IGNORECASE,
)
_ABOUT_EARLIER_RE = re.compile(r"\b(?:tadi|barusan|sebelumnya)\b", re.IGNORECASE)
_SAVE_REQUEST_RE = re.compile(r"^(?:tolong\s+)?(?:simpan|ingat|catat)\w*\s[^:]{0,20}:\s*", re.IGNORECASE)
_SMALL_TALK_WORDS = 4


@dataclass(frozen=True)
class VisitNotes:
    topics: tuple[str, ...] = ()
    highlights: tuple[str, ...] = ()


def asks_to_keep_quiet(text: str) -> bool:
    return _KEEP_QUIET_RE.search(text) is not None


def is_about_earlier_message(text: str) -> bool:
    """"Yang tadi jangan bilang Aris" instead of "Aku pindah kerja, jangan bilang Aris"."""
    rest = _KEEP_QUIET_RE.sub(" ", text)
    return _ABOUT_EARLIER_RE.search(text) is not None or len(rest.split()) <= _SMALL_TALK_WORDS


def read_visit_notes(
    text: str, *, owner_names: Sequence[str], speaker_names: Sequence[str] = ()
) -> VisitNotes:
    """General topics of one message, and the sentences worth retelling word for word.

    Feelings, health, money, love, and opinions about the owner become a general label;
    the owner is sent to the person for those.
    """
    if asks_to_keep_quiet(text):
        return VisitNotes()
    topics = [
        label for label, words in _TOPICS if re.search(rf"\b(?:{words})\b", text, re.IGNORECASE)
    ]
    owner = name_tokens(*owner_names)
    highlights: list[str] = []
    for sentence in re.findall(r"[^.!?\n]+[.!?]*", text):
        sentence = _SAVE_REQUEST_RE.sub("", sentence.strip())
        if _PERSONAL_RE.search(sentence):
            if PERSONAL_TOPIC not in topics:
                topics.append(PERSONAL_TOPIC)
            continue
        if (
            sentence.endswith("?")
            or not re.search(r"\b(?:aku|saya|gue|gw|gua|kami|kita)\b", sentence, re.IGNORECASE)
            or len(sentence.split()) < _SMALL_TALK_WORDS
            or is_bare_introduction(sentence, *speaker_names)
            or name_tokens(sentence) & owner
            or re.search(r"\b(?:namaku|nama\s+(?:saya|aku)|kamu)\b", sentence, re.IGNORECASE)
            or MemoryPolicy.contains_sensitive_or_prohibited_content(sentence) is not None
        ):
            continue
        highlights.append(sentence.rstrip(".!")[:200])
    return VisitNotes(tuple(topics), tuple(highlights))


# ----------------------------------------------------------------------
# Reading the owner's question
# ----------------------------------------------------------------------


class Ask(str, Enum):
    WHO = "who"  # "Tadi kamu ngobrol sama siapa?"
    SAID = "said"  # "Tadi Cici ngomong apa?"
    NEW_PEOPLE = "new_people"
    NEWS = "news"  # "Ada informasi baru tentang teman-temanku?"
    ABOUT = "about"  # "Cici itu siapa?"
    NOT_MET = "not_met"  # "Tadi Budi ngomong apa?" when no Budi ever talked to CASSANDRA


@dataclass(frozen=True)
class RecallQuestion:
    kind: Ask
    person: Optional[Person] = None
    name: str = ""  # as typed, when it belongs to nobody who talked to CASSANDRA


_TALK = r"(?:ngobrol|ngechat|chat|chattan|bicara|ngomong|cerita|curhat|bilang|kenalan|kenal|nanya|tanya)\w*"
_USE = r"(?:pakai|pake|makai|make|gunain|menggunakan|nyoba|buka)"
_YOU = r"(?:kamu|kmu|lu|lo|elu|cassandra)"
_ME_RE = re.compile(r"\b(?:aku|saya|gue|gw|gua|kita|kami)\b", re.IGNORECASE)
_WHO_RES = (
    re.compile(rf"\bsiapa\b(?:\s+[\w'\-]+){{0,5}}?\s+(?:{_TALK}|{_USE})\b.*\b(?:{_YOU}|laptop(?:ku)?|komputer(?:ku)?|aplikasi|app|ini)\b", re.IGNORECASE),
    re.compile(rf"\b{_YOU}\b(?:\s+[\w'\-]+){{0,4}}?\s+{_TALK}\s+(?:sama|dengan|ama|bareng)\s+siapa\b", re.IGNORECASE),
    re.compile(rf"\bada\s+(?:yang|orang|siapa)\b.*\b(?:{_TALK}\s+(?:sama|dengan|ama)\s+{_YOU}|{_USE}\s+(?:{_YOU}|laptop(?:ku)?|komputer(?:ku)?|aplikasi|app))\b", re.IGNORECASE),
)  # fmt: skip
_NEW_PEOPLE_RE = re.compile(
    rf"\b(?:orang|siapa|teman|temen|kenalan)\b.*\bbaru\s+(?:aja\s+|saja\s+)?(?:kenal\w*|ngobrol|ketemu)\b"
    rf"|\b(?:kenalan|orang|teman)\s+baru\b.*\b(?:kenal\w*|ngobrol)\s+(?:sama|dengan|ama)\s+{_YOU}\b"
    rf"|\b{_YOU}\b.*\b(?:kenalan|orang|teman)\s+baru\b"
    r"|\bada\s+(?:kenalan|orang)\s+baru(?:\s+(?:nggak|gak|ga|tidak|lagi|tadi|hari\s+ini|yang\s+datang))*\s*\?",
    re.IGNORECASE,
)
_NEWS_RE = re.compile(
    r"\b(?:info|informasi|kabar|berita|cerita|catatan)\w*\s+(?:yang\s+)?(?:baru|terbaru)\b.*"
    r"\b(?:te?man\w*|temen\w*|orang\w*|keluarga\w*|mereka|pacar\w*|dia)\b",
    re.IGNORECASE,
)

_NAME = r"(?P<name>(?-i:[A-Z])[a-z'\-]{1,20}(?:\s+(?-i:[A-Z])[a-z'\-]{1,20}){0,2})"
_ENDS = r"(?:\s+(?:aja|saja|ya|yah|sih|tadi|barusan|(?:ke|sama|dengan)\s+kamu))*\s*\?*\s*$"
# Only words like "tadi" or "ke kamu" make it a question about CASSANDRA's conversations.
# "Presiden ngomong apa soal pajak?" is a question about the world
_NOT_MET_RES = (
    re.compile(rf"\b{_NAME}(?:\s+(?:itu|tadi|barusan|sempat|ada))*\s+{_TALK}\s+(?:soal\s+)?apa{_ENDS}", re.IGNORECASE),
    re.compile(rf"\b{_YOU}\b(?:\s+[\w'\-]+){{0,3}}?\s+{_TALK}(?:\s+[\w'\-]+){{0,3}}?\s+(?:sama|dengan|ama|bareng)\s+{_NAME}{_ENDS}", re.IGNORECASE),
    re.compile(rf"\b{_NAME}(?:\s+(?:itu|tadi|barusan|sempat|pernah|udah|sudah))*\s+{_TALK}(?:\s+(?:apa|aja|saja))*\s+(?:sama|dengan|ama|ke)\s+{_YOU}\b", re.IGNORECASE),
)  # fmt: skip
_NOT_NAMES = frozenset(
    """tadi barusan kemarin hari apa apakah siapa emang emangnya memang memangnya kalau terus jadi
    eh oh oke hei halo hai si""".split()
)


def _named_stranger(sentence: str) -> str:
    """The name in "Tadi Budi ngomong apa?", or an empty text."""
    if _ME_RE.search(sentence) or not re.search(
        rf"\b(?:tadi|barusan|pernah|udah|sudah|ke\s+{_YOU})\b", sentence, re.IGNORECASE
    ):
        return ""
    for pattern in _NOT_MET_RES:
        match = pattern.search(sentence)
        if match is None:
            continue
        words = match.group("name").split()
        while words and words[0].lower() in _NOT_NAMES:
            words.pop(0)
        if words and not {w.lower() for w in words} & (_NOT_NAMES | _NAME_BLACKLIST):
            return " ".join(words)
    return ""


def read_recall_question(text: str, people: Sequence[Person]) -> Optional[RecallQuestion]:
    """A question about conversations CASSANDRA had with others. None for anything else."""
    visited = [p for p in people if p.profile is not None and not p.is_owner]
    for sentence in re.findall(r"[^.!?\n]+[.!?]*", text):
        sentence = sentence.strip()
        if "?" not in sentence and not re.search(r"\b(?:siapa|apa)\b", sentence, re.IGNORECASE):
            continue
        if _NEW_PEOPLE_RE.search(sentence):
            return RecallQuestion(Ask.NEW_PEOPLE)
        if any(r.search(sentence) for r in _WHO_RES) and not re.search(
            rf"\b(?:aku|saya|gue)\s+(?:[\w'\-]+\s+){{0,2}}{_TALK}", sentence, re.IGNORECASE
        ):
            return RecallQuestion(Ask.WHO)
        words = name_tokens(sentence)
        person = next((p for p in visited if words & name_tokens(*p.names)), None)
        if person is None:
            if _NEWS_RE.search(sentence):
                return RecallQuestion(Ask.NEWS)
            stranger = _named_stranger(sentence)
            if stranger and not name_tokens(stranger) & name_tokens(*people[0].names):
                return RecallQuestion(Ask.NOT_MET, name=stranger)
            continue
        name = "|".join(re.escape(n) for n in name_tokens(*person.names))
        about_me = re.sub(r"\b(?:soal|tentang|mengenai)\s+(?:aku|saya|gue)\b", "", sentence, flags=re.IGNORECASE)
        if not _ME_RE.search(about_me) and (
            re.search(rf"\b(?:{name})\b(?:\s+[\w'\-]+){{0,3}}?\s+{_TALK}(?:\s+[\w'\-]+){{0,4}}?\s+(?:apa|soal|tentang|gimana)\b", sentence, re.IGNORECASE)
            or re.search(rf"\b(?:apa|apaan)\b.*\b(?:{name})\b.*\b{_TALK}", sentence, re.IGNORECASE)
            or re.search(rf"\b{_TALK}\s+(?:soal\s+)?apa\b.*\b(?:{name})\b", sentence, re.IGNORECASE)
            or re.search(rf"\b(?:kabar|info\w*|berita)\b.*\b(?:{name})\b", sentence, re.IGNORECASE)
        ):  # fmt: skip
            return RecallQuestion(Ask.SAID, person)
        if re.search(rf"\b(?:{name})\s+(?:itu\s+|tuh\s+|ini\s+)?siapa\b|\bsiapa\s+(?:itu\s+|sih\s+|si\s+)*(?:{name})\b", sentence, re.IGNORECASE):  # fmt: skip
            return RecallQuestion(Ask.ABOUT, person)
    return None


@dataclass(frozen=True)
class _Window:
    since: datetime
    until: datetime
    label: str  # how the answer calls it


def _window(text: str, now: datetime) -> Optional[_Window]:
    """The time a question is about, or None when it names none."""
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if re.search(r"\bkemarin\b", text, re.IGNORECASE):
        return _Window(midnight - timedelta(days=1), midnight, "Kemarin")
    if re.search(r"\b(?:minggu\s+ini|seminggu|beberapa\s+hari)\b", text, re.IGNORECASE):
        return _Window(now - timedelta(days=7), now, "Seminggu terakhir")
    if re.search(r"\b(?:bulan\s+ini|sebulan)\b", text, re.IGNORECASE):
        return _Window(now - timedelta(days=30), now, "Sebulan terakhir")
    if re.search(r"\b(?:tadi|barusan|hari\s+ini)\b", text, re.IGNORECASE):
        return _Window(min(midnight, now - timedelta(hours=12)), now, "Tadi")
    return None


# ----------------------------------------------------------------------
# Answering
# ----------------------------------------------------------------------

_LOCAL_ANSWER_WORDS = 22  # longer messages say more than the relationship
_STAYS_IN_FOCUS = 3  # messages for which "dia" may still mean the person just named
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des")
_CAVEAT = "Aku mengenalinya hanya dari nama yang diketik, bukan dari suara atau wajah."
_NOT_HIM_RE = re.compile(
    r"\b(?:orang\s+(?:lain|yang\s+beda)|beda\s+orang|bukan\s+(?:\w+\s+)?yang\s+(?:aku|ku)\s*kenal|"
    r"(?:nggak|gak|ga|tidak)\s+kenal)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Open:
    """Something the owner was asked and has not answered yet."""

    person: Person
    claimed: Optional[str] = None  # relationship to confirm; None asks whether it is them
    asks_relationship: bool = False


def _join(parts: Sequence[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} dan {parts[-1]}"


class SocialRecall:
    """Tells the owner about visits, and records what the owner says about people."""

    def __init__(
        self,
        memory_manager: Any,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc).astimezone(),
    ) -> None:
        self._manager = memory_manager
        self._profiles = memory_manager.profiles
        self._registry = PersonRegistry(memory_manager)
        self._social = SocialMemory(memory_manager)
        self._now = now
        self._open: Optional[_Open] = None
        self._focus: Optional[Person] = None
        self._focus_left = 0
        self._told: set[str] = set()  # people this owner heard about since the app was opened

    @property
    def awaits_answer(self) -> bool:
        return self._open is not None

    def forget_context(self) -> None:
        """Somebody else is talking, or a person was removed."""
        self._open = self._focus = None
        self._focus_left = 0

    def refuse(self, text: str) -> Optional[str]:
        """The same questions from anybody who is not certainly the owner."""
        people = self._registry.people()
        question = read_recall_question(text, people)
        speaker = self._manager.active_speaker
        if question is None or question.kind is Ask.ABOUT:
            return None
        if question.person is not None and question.person.key == speaker.profile_id:
            return None
        owner = people[0].name
        if speaker.is_owner:
            return (
                f'Itu kuceritakan setelah kamu menekan tombol "Ini {owner}" di bagian atas, karena '
                "sekarang aku mengenalimu hanya dari nama yang diketik."
            )
        return f"Siapa yang ngobrol denganku dan apa isinya hanya kuceritakan ke {owner}, pemilik perangkat ini."

    def answer(
        self, text: str, *, session_id: Optional[str] = None, told_by_owner: Sequence[str] = ()
    ) -> Optional[str]:
        """Reply to the owner, or None when the message is not about other people's visits.

        Call only when the owner used the device (``SpeakerPermissions.administer``).
        ``told_by_owner`` holds their earlier messages: "Tadi Budi bilang apa?" may ask for a
        story of their own.
        """
        opened, self._open = self._open, None
        people = self._registry.people()
        if opened is not None:
            current = next((p for p in people if p.key == opened.person.key), None)
            if current is not None:
                reply = self._take_answer(opened, current, text, session_id)
                if reply is not None:
                    return reply if self._is_short(text) else None
        question = read_recall_question(text, people)
        if question is not None and question.kind is Ask.NOT_MET:
            talked = re.compile(rf"\b{_TALK}|\bkata(?:nya)?\b", re.IGNORECASE)
            if any(
                name_tokens(question.name) & name_tokens(t)
                and talked.search(t)
                and read_recall_question(t, people) is None
                for t in told_by_owner
            ):
                return None
            return self._tell_not_met(question.name, people, text)
        if question is not None:
            return self._tell(question, text)
        return self._take_statement(text, people, session_id)

    # -- the owner answers or corrects ---------------------------------------

    @staticmethod
    def _is_short(text: str) -> bool:
        return "?" not in text and len(text.split()) <= _LOCAL_ANSWER_WORDS

    def _look_at(self, person: Person) -> None:
        self._focus, self._focus_left = person, _STAYS_IN_FOCUS
        self._told.add(person.key)

    def _take_answer(
        self, opened: _Open, person: Person, text: str, session_id: Optional[str]
    ) -> Optional[str]:
        yes, no = YES_RE.match(text), NO_RE.match(text)
        if _NOT_HIM_RE.search(text):
            return self._separate(person)
        statement = read_owner_statement(text, names=person.names, subject_is_clear=True)
        if statement is None and opened.asks_relationship:
            words = re.sub(r"\b(?:cuma|cuman|hanya|aja|saja|kok|sih|biasa|dia|itu)\b", " ", text, flags=re.IGNORECASE)
            kind = relation_type(re.sub(r"(?:an|ku)?[\s.!]*$", "", words.strip()))
            statement = OwnerStatement(relationship=kind) if kind else None
        if statement is None and yes is not None:
            statement = OwnerStatement(relationship=opened.claimed)
        elif statement is None and no is not None:
            if opened.claimed is None:
                return self._separate(person)
            statement = OwnerStatement(denied=opened.claimed)
        if statement is None:
            return None
        return self._apply(person, statement, text, session_id)

    def _take_statement(
        self, text: str, people: Sequence[Person], session_id: Optional[str]
    ) -> Optional[str]:
        focus = self._focus if self._focus_left > 0 else None
        self._focus_left -= 1
        for person in people:
            if person.profile is None or person.is_owner:
                continue
            in_focus = focus is not None and focus.key == person.key
            # A visitor is only taken for the person the owner means after the owner heard of
            # the visit; otherwise "Cici itu pacarku" is just about Cici
            known = person.key in self._told or person.profile.link_evidence == LinkEvidence.OWNER.value
            if not known:
                continue
            statement = read_owner_statement(text, names=person.names, subject_is_clear=False)
            if statement is None and in_focus and re.search(
                r"\b(?:dia|doi|ia|kami|kita)\b", text, re.IGNORECASE
            ):
                statement = read_owner_statement(text, names=person.names, subject_is_clear=True)
            if statement is None:
                continue
            reply = self._apply(person, statement, text, session_id)
            return reply if self._is_short(text) else None
        return None

    def _apply(
        self, person: Person, said: OwnerStatement, text: str, session_id: Optional[str]
    ) -> str:
        assert person.profile is not None
        before = self._social.state(person.profile)
        actor = self._manager.active_profile
        state = self._social.owner_states(
            person.profile, said.relationship, denied=said.denied, ended=said.ended,
            actor=actor, statement=text, session_id=session_id,
        )
        self._look_at(person)
        name = person.name
        earlier = before.verified or (before.claim.relationship if before.claim and said.ended else None)
        if said.relationship is None and said.denied is None:
            current = f" Catatanmu tentang dia: {yours(state.verified)}." if state.verified else ""
            return f"Baik, kucatat bahwa itu memang {name} yang kamu kenal.{current}"
        if state.verified is None:
            self._open = _Open(person, asks_relationship=True)
            return (
                f"Oke, pengakuan bahwa {name} {yours(said.denied)} kutandai tidak benar. "
                f"Kalau begitu, {name} itu siapanya kamu?"
            )
        if earlier and earlier != state.verified:
            return (
                f"Baik, catatannya kuperbarui: sekarang {name} {yours(state.verified)}. Status "
                f"sebelumnya, {yours(earlier)}, tetap ada sebagai riwayat dan tidak kuanggap berlaku lagi."
            )
        if said.denied and before.claim is not None:
            return (
                f"Baik, kucatat: {name} {yours(state.verified)}, bukan {yours(said.denied)}. "
                "Pengakuannya kutandai tidak sesuai."
            )
        return f"Baik, sekarang sudah dipastikan olehmu: {name} {yours(state.verified)}."

    def _separate(self, person: Person) -> str:
        assert person.profile is not None
        self._social.owner_separates(person.profile, actor=self._manager.active_profile)
        self._look_at(person)
        return (
            f"Oke, {person.name} yang ngobrol denganku kucatat sebagai orang yang berbeda dari "
            "orang yang kamu kenal."
        )

    # -- telling ---------------------------------------------------------------

    def _visits(self, window: Optional[_Window], profile_id: Optional[str] = None) -> list[Visit]:
        bounds: dict[str, str] = {}
        if window is not None:
            bounds = {
                "since": window.since.astimezone(timezone.utc).isoformat(),
                "until": window.until.astimezone(timezone.utc).isoformat(),
            }
        return list(
            self._profiles.list_visits(
                actor=self._manager.active_profile, profile_id=profile_id, **bounds
            )
        )

    def _tell(self, question: RecallQuestion, text: str) -> str:
        window = _window(text, self._now())
        if question.kind is Ask.WHO:
            return self._tell_who(window)
        if question.kind is Ask.NEW_PEOPLE:
            return self._tell_new_people(window)
        if question.kind is Ask.NEWS:
            return self._tell_news(window)
        assert question.person is not None
        return self._tell_about(question.person, window, only_who=question.kind is Ask.ABOUT)

    def _when(self, iso: str) -> str:
        moment, now = datetime.fromisoformat(iso).astimezone(), self._now()
        days = (now.date() - moment.date()).days
        if days == 0:
            return f"tadi sekitar pukul {moment:%H.%M}"
        if days == 1:
            return f"kemarin sekitar pukul {moment:%H.%M}"
        return f"pada {moment.day} {_MONTHS[moment.month - 1]} sekitar pukul {moment:%H.%M}"

    def _person_of(self, visit: Visit, people: Sequence[Person]) -> Optional[Person]:
        return next((p for p in people if p.key == visit.profile_id), None)

    def _introduce(self, person: Person, state: RelationshipState) -> str:
        profile = person.profile
        assert profile is not None
        if state.verified:
            return f"{person.name}, {yours(state.verified)}"
        full = profile.full_name or profile.display_name
        called = f" dan biasa dipanggil {person.name}" if full != person.name else ""
        return f"seseorang yang memperkenalkan diri sebagai {full}{called}"

    def _relationship(self, person: Person, state: RelationshipState) -> list[str]:
        profile, claim = person.profile, state.claim
        assert profile is not None
        said: list[str] = []
        if profile.link_evidence == LinkEvidence.SELF.value:
            about = f", {yours(state.contact_relationship)}" if state.contact_relationship else ""
            said.append(f"Menurut pengakuannya, dia {person.name} yang kamu kenal{about}.")
        if claim is not None and state.verified:
            said.append(
                f"Dia bilang dia {yours(claim.relationship)}, padahal di catatanmu dia {yours(state.verified)}."
            )
        elif claim is not None:
            said.append(
                f"Dia bilang dia {yours(claim.relationship)}, tapi status itu masih menunggu konfirmasi darimu."
            )
        return said

    def _ask_about(self, person: Person, state: RelationshipState) -> Optional[str]:
        profile = person.profile
        assert profile is not None
        if state.claim is not None and state.claim.status is RelationshipStatus.SELF_CLAIMED:
            self._open = _Open(person, claimed=state.claim.relationship)
            return f"Apa benar {person.name} {yours(state.claim.relationship)}?"
        if profile.link_evidence == LinkEvidence.SELF.value:
            self._open = _Open(person)
            return f"Apa itu memang {person.name} yang kamu kenal?"
        return None

    @staticmethod
    def _topics(visits: Sequence[Visit]) -> str:
        topics = list(dict.fromkeys(t for v in visits for t in v.topics if t != PERSONAL_TOPIC))
        return f"Topik umumnya {_join(topics[:4])}." if topics else ""

    def _tell_who(self, window: Optional[_Window]) -> str:
        visits = self._visits(window)
        lead = ""
        if not visits and window is not None:
            visits = self._visits(None)[:1]
            lead = f"{window.label} tidak ada orang lain yang ngobrol denganku. "
            if visits:
                lead += "Yang terakhir, "
        if not visits:
            return lead.strip() or "Belum ada orang lain yang ngobrol denganku."
        people = self._registry.people()
        by_person: dict[str, list[Visit]] = {}
        for visit in visits:
            known = self._person_of(visit, people)
            key = known.key if known else f"{visit.name or ''}:{visit.session_id if not visit.name else ''}"
            by_person.setdefault(key, []).append(visit)
        if window is None:  # no time named: the latest few say more than everybody ever
            by_person = dict(list(by_person.items())[:3])
        groups = list(by_person.values())
        if len(groups) == 1:
            return lead + self._tell_one(groups[0], people, starts_sentence=not lead)
        shown = []
        question: Optional[str] = None
        for group in groups[:4]:
            person = self._person_of(group[0], people)
            if person is None:
                shown.append(f"{group[0].name or 'seseorang yang tidak menyebutkan nama'}, {self._when(group[0].started_at)}")
                continue
            self._told.add(person.key)
            state = self._social.state(person.profile)
            claim = (
                f", yang bilang dia {yours(state.claim.relationship)} (belum kamu pastikan)"
                if state.claim and not state.verified else ""
            )
            label = f"{person.name}, {yours(state.verified)}" if state.verified else person.name
            shown.append(f"{label}{claim}, {self._when(group[0].started_at)}")
            question = question or self._ask_about(person, state)
        more = f" Masih ada {len(groups) - 4} lagi di daftar orang yang dikenal." if len(groups) > 4 else ""
        parts = [f"{window.label if window else 'Terakhir'} aku ngobrol dengan {len(groups)} orang: {'; '.join(shown)}.{more}",
                 "Aku mengenali mereka hanya dari nama yang diketik, bukan dari suara atau wajah.", question]  # fmt: skip
        return " ".join(p for p in parts if p)

    def _tell_one(self, visits: Sequence[Visit], people: Sequence[Person], *, starts_sentence: bool) -> str:
        latest = visits[0]
        person = self._person_of(latest, people)
        when = self._when(latest.started_at)
        when = when[0].upper() + when[1:] if starts_sentence else when
        if person is None:
            who = f"seseorang yang menyebut dirinya {latest.name}" if latest.name else "seseorang yang tidak menyebutkan namanya"
            claims = self._social.claims_in_session(latest.session_id)
            claimed = f"Dia bilang dia {yours(claims[0].relationship)}, tapi itu belum dipastikan." if claims else ""
            unsure = "" if latest.name else "Jadi aku tidak tahu itu siapa."
            parts = [f"{when} aku ngobrol dengan {who}.", unsure, claimed, self._topics(visits),
                     "Isi obrolannya tidak kusimpan.", _CAVEAT if latest.name else ""]  # fmt: skip
            return " ".join(p for p in parts if p)
        state = self._social.state(person.profile)
        self._look_at(person)
        parts = [f"{when} aku ngobrol dengan {self._introduce(person, state)}.",
                 *self._relationship(person, state), self._topics(visits), _CAVEAT,
                 self._ask_about(person, state)]  # fmt: skip
        return " ".join(p for p in parts if p)

    def _tell_about(self, person: Person, window: Optional[_Window], *, only_who: bool) -> str:
        profile = person.profile
        assert profile is not None
        state = self._social.state(profile)
        visits = self._visits(window, profile.profile_id)
        lead = ""
        if not visits and window is not None:
            visits = self._visits(None, profile.profile_id)
            lead = f"{window.label} {person.name} tidak ngobrol denganku. "
        self._look_at(person)
        if not visits:
            return lead.strip() or f"{person.name} belum pernah ngobrol denganku."
        latest = visits[0]
        if only_who:
            parts = [f"{person.name} itu {self._introduce(person, state)}." if not state.verified
                     else f"{person.name} itu {yours(state.verified)}.",
                     *self._relationship(person, state),
                     f"Terakhir ngobrol denganku {self._when(latest.started_at)}.", _CAVEAT,
                     self._ask_about(person, state)]  # fmt: skip
            return " ".join(p for p in parts if p)

        if window is None or lead:
            visits = visits[:1]
        quotes = [str(h["text"]) for v in reversed(visits) for h in v.highlights][-3:]
        when = self._when(latest.started_at)
        if quotes:
            told = f"{when[0].upper()}{when[1:]} {person.name} bilang, " + _join([f'"{q}"' for q in quotes]) + "."
        elif profile.consent_state != ConsentState.GIVEN.value:
            told = (
                f"{person.name} ngobrol denganku {when}, tapi isinya tidak kusimpan karena "
                f"{person.name} belum menyetujuinya."
            )
        else:
            told = f"{person.name} ngobrol denganku {when}, tapi tidak ada kalimat yang kucatat dari situ."
        personal = any(PERSONAL_TOPIC in v.topics for v in visits)
        parts = [lead.strip(), told, self._topics(visits),
                 f"Ada juga cerita pribadi yang lebih baik kamu tanyakan langsung ke {person.name}." if personal else "",
                 *self._relationship(person, state)[-1:], self._ask_about(person, state)]  # fmt: skip
        return " ".join(p for p in parts if p)

    def _tell_not_met(self, name: str, people: Sequence[Person], text: str) -> str:
        """Nobody of this name talked to CASSANDRA. The model would make up what they said."""
        is_contact = any(name_tokens(name) & name_tokens(*p.names) for p in people)
        told = (
            f"{name} belum pernah ngobrol langsung denganku. Yang kutahu tentang dia hanya dari ceritamu."
            if is_contact
            else f"Belum ada yang memperkenalkan diri sebagai {name} kepadaku, jadi aku tidak tahu."
        )
        window = _window(text, self._now())
        return f"{told} {self._tell_who(window)}" if window and self._visits(window) else told

    def _tell_new_people(self, window: Optional[_Window]) -> str:
        since = window.since if window else self._now() - timedelta(days=7)
        label = window.label if window else "Seminggu terakhir"
        visits = self._visits(None)
        new = [
            p
            for p in self._registry.people()
            if p.profile is not None
            and not p.is_owner
            and datetime.fromisoformat(p.profile.created_at) >= since
            and any(v.profile_id == p.key for v in visits)
        ]
        unnamed = sum(
            1 for v in visits if v.name is None and datetime.fromisoformat(v.started_at) >= since
        )
        if len(new) == 1:
            own = [v for v in visits if v.profile_id == new[0].key]
            tail = f" Ada juga {unnamed} obrolan dari orang yang tidak menyebutkan nama." if unnamed else ""
            return f"Ada. {self._tell_one(own, new, starts_sentence=True)}{tail}"
        if not new:
            if unnamed:
                return f"{label} ada {unnamed} obrolan dari orang yang tidak menyebutkan nama, jadi aku tidak tahu itu siapa."
            return f"{label} tidak ada orang baru yang kenalan denganku."
        self._told.update(p.key for p in new)
        shown = []
        for person in new[:5]:
            state = self._social.state(person.profile)
            claim = f", bilang dia {yours(state.claim.relationship)}" if state.claim and not state.verified else ""
            claim = f", {yours(state.verified)}" if state.verified else claim
            shown.append(f"{person.name} ({self._when(person.profile.created_at)}{claim})")
        return (
            f"{label} ada {len(new)} orang baru: {_join(shown)}. Aku mengenali mereka hanya dari "
            "nama yang diketik, bukan dari suara atau wajah."
        )

    def _tell_news(self, window: Optional[_Window]) -> str:
        window = window or _Window(self._now() - timedelta(days=7), self._now(), "Seminggu terakhir")
        visits = self._visits(window)
        news: list[str] = []
        question: Optional[str] = None
        for person in self._registry.people():
            own = [v for v in visits if v.profile_id == person.key]
            if person.profile is None or person.is_owner or not own:
                continue
            state = self._social.state(person.profile)
            self._told.add(person.key)
            quotes = [str(h["text"]) for v in reversed(own) for h in v.highlights][-2:]
            found = [f"{person.name} bilang, " + _join([f'"{q}"' for q in quotes]) + "."] if quotes else []
            if state.claim is not None and not state.verified:
                found.append(f"{person.name} mengaku {yours(state.claim.relationship)}, belum kamu pastikan.")
                question = question or self._ask_about(person, state)
            news += found or [f"{person.name} ngobrol denganku {self._when(own[0].started_at)}. {self._topics(own)}".strip()]
        if not news:
            return f"{window.label} tidak ada informasi baru dari obrolan dengan orang lain."
        return " ".join([f"Dari obrolan {window.label.lower()}:", *news[:5], question or ""]).strip()
