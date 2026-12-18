"""Who said a statement, whom it is about, and how it was meant (M5.6).

Rule based and deliberately modest: when a sentence does not show its subject, the
subject stays empty instead of being guessed. ``ConversationStateTracker`` uses it for the
working context and ``MemoryExtractor`` stores it next to every memory.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable, Optional, Sequence

from continual_learning.user_profiles import name_tokens
from core.person_names import mentions


class Stance(str, Enum):
    FACT = "fact"
    OPINION = "opinion"
    CONJECTURE = "conjecture"
    CORRECTION = "correction"


class Basis(str, Enum):
    FIRSTHAND = "firsthand"
    HEARSAY = "hearsay"


_STANCE_LABELS = {Stance.OPINION: "pendapat", Stance.CONJECTURE: "dugaan"}


@dataclass(frozen=True)
class StatementAttribution:
    speaker: Optional[str]
    speaker_id: str
    subjects: tuple[str, ...] = ()
    stance: Stance = Stance.FACT
    basis: Basis = Basis.FIRSTHAND
    heard_from: Optional[str] = None
    about_time: Optional[str] = None  # as the speaker put it, for example "kemarin"
    said_at: str = ""
    speaker_confidence: float = 1.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: Optional[str]) -> Optional["StatementAttribution"]:
        """None for memories written before attribution was recorded."""
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return cls(
                **{
                    **data,
                    "subjects": tuple(data.get("subjects", ())),
                    "stance": Stance(data.get("stance", Stance.FACT.value)),
                    "basis": Basis(data.get("basis", Basis.FIRSTHAND.value)),
                }
            )
        except (TypeError, ValueError):
            return None

    def note(self) -> str:
        """Short remark for prompts. Empty for a plain statement about oneself."""
        others = [s for s in self.subjects if not name_tokens(s) & name_tokens(self.speaker)]
        parts = [f"tentang {' dan '.join(others[:2])}"] if others else []
        parts += remark_parts(self.stance, self.basis, self.heard_from)
        return ", ".join(parts)


def note_for(stored: Optional[str]) -> str:
    """``StatementAttribution.note`` of a stored memory. Empty when none was recorded."""
    attribution = StatementAttribution.from_json(stored)
    return attribution.note() if attribution else ""


def remark_parts(
    stance: Stance, basis: Basis, heard_from: Optional[str] = None
) -> list[str]:
    parts = [_STANCE_LABELS[stance]] if stance in _STANCE_LABELS else []
    if basis is Basis.HEARSAY:
        parts.append(f"kata {heard_from}" if heard_from else "kabar dari orang lain")
    return parts


# ----------------------------------------------------------------------
# Subject of a clause
# ----------------------------------------------------------------------

_FIRST_PERSON = r"(?:aku|akunya|saya|gue|gua|gw|i|i'm)"
_THIRD_PERSON = r"(?:dia|dianya|ia|beliau|doi|mereka)"
_RELATION = (
    r"(?:teman|temen|sahabat|pacar|mantan|adik|adek|kakak|abang|ibu|mama|bunda|ayah|bapak|papa|"
    r"suami|istri|sepupu|tunangan|om|tante|dosen|bos|atasan|rekan\s+kerja|tetangga)"
    r"(?:ku|nya|\s+(?:aku|saya|gue))?"
)
_TIME = (
    r"(?:kemarin(?:\s+(?:malam|sore|pagi|siang))?|tadi(?:\s+(?:malam|sore|pagi|siang))?|semalam|"
    r"barusan|hari\s+ini|besok|lusa|(?:minggu|bulan|tahun)\s+(?:lalu|kemarin|ini|depan)|"
    r"\w+\s+hari\s+(?:lalu|yang\s+lalu))"
)
_LEAD_IN = (
    r"(?:(?:eh|oh|ya|iya|jadi|terus|trus|nah|btw|dan|tapi|tetapi|namun|sedangkan|sementara|soalnya|karena|kalau|kalo|waktu|pas|si|"
    r"bukan|ternyata|sebenarnya|sekarang|katanya|kata\s+\w+|dengar-dengar|denger-denger|"
    r"menurutku|menurut\s+\w+|kayaknya|sepertinya|mungkin|kurasa|"
    r"aku\s+(?:rasa|kira|pikir|dengar|denger|cerita)(?:\s+(?:ya|kalau|kalo|bahwa))*|"
    rf"{_TIME})[\s,]+)*"
)
_ADVERB = (
    r"(?:(?:yang|itu|tuh|juga|memang|emang|lagi|sedang|masih|sudah|udah|baru|mau|akan|bakal|"
    r"nggak|gak|ga|tidak|belum|pernah|sering|selalu|jarang|agak|sangat|bisa|harus|"
    rf"{_TIME})\s+)*"
)
# Verbs and states that only a person can have. A capitalized first word is not enough:
# "Skripsi lagi macet" starts with a capital letter too.
_PERSON_PREDICATE = (
    r"(?:sakit|demam|flu|dirawat|capek|cape|lelah|stres|stress|sedih|senang|marah|kesal|kesel|"
    r"ngambek|kecewa|cemas|takut|bingung|bahagia|nangis|menangis|kangen|suka|benci|bilang|"
    r"cerita|curhat|ngomong|tanya|nanya|ngajak|mengajak|minta|janji|nelpon|telepon|chat|"
    r"datang|dateng|pulang|pergi|berangkat|pindah|ganti|tinggal|lahir|meninggal|menikah|nikah|putus|"
    r"lulus|kuliah|kerja|bekerja|magang|sekolah|mengambil|ngambil|ambil|belajar|sibuk|punya|beli|"
    r"ulang\s+tahun|anak|mahasiswa|mahasiswi|dokter|guru|orangnya|namanya|merasa|ngerasa|pengen|"
    rf"ingin|bantu|bantuin|main|tidur|makan|umurnya|jurusan|jurusannya|prodi|prodinya|program\s+studi|semester|kampusnya|jadi|{_RELATION})"
)
_NOT_A_PERSON = frozenset(
    """aku akunya saya gue gua gw dia dianya ia beliau doi skripsi tugas kuliah kerja kerjaan magang kantor kampus sekolah hari badan kepala perut
    mata gigi punggung kaki tangan hati pikiran rumah cuaca proyek project laptop motor mobil
    semua semuanya orang teman banyak kadang sering cuma hanya biar supaya tolong mohon jangan
    kamu cassandra kita kami mereka siapa apa kenapa bagaimana gimana kapan mana lalu kemudian
    akhirnya besok nanti tadi kemarin semalam barusan sekarang mungkin kayaknya sepertinya
    katanya menurutku makasih halo hai ini itu ada udah sudah belum masih lagi sedang mau ingin
    kurang tidak nggak gak bukan baru pagi siang sore malam minggu bulan tahun capek lelah
    simpan catat ingat ingatkan lupakan hapus dengar dengarkan dengerin coba lihat liat jelaskan
    jelasin ceritakan ceritain kasih buat bikin ajak boleh bisa harus perlu mulai berhenti selesai
    habis abis sempat gagal berhasil langsung malah rasanya pengen pingin ayo yuk yok kalau kalo
    waktu saat pas sebelum sesudah setelah selama sejak terus jadi tapi dan atau karena soalnya
    selain untuk dari dengan sama pernah jarang selalu senang sedih rencana rencananya niatnya
    untung untungnya alhamdulillah syukurlah pulang pergi berangkat lagian padahal meski walau""".split()
)
_NAMED_SUBJECT_RE = re.compile(
    rf"^(?i:{_LEAD_IN})(?i:(?:{_RELATION})\s+)?"
    r"(?P<name>[A-Z][a-z'\-]{1,22}(?:\s+[A-Z][a-z'\-]{1,22})?)\s+"
    rf"(?i:{_ADVERB}{_PERSON_PREDICATE})\b"
)
# "yang sakit itu Cici"
_CLEFT_SUBJECT_RE = re.compile(
    r"\b(?i:yang)\s+(?:\w+\s+){1,4}?(?i:itu|tuh|adalah)\s+(?P<name>[A-Z][a-z'\-]{1,22})\b"
)
_PLAIN_SUBJECT_RE = re.compile(
    rf"^{_LEAD_IN}(?:(?P<first>{_FIRST_PERSON})|(?P<third>{_THIRD_PERSON})|(?P<relation>{_RELATION}))\b",
    re.IGNORECASE,
)
_HAS_FIRST_PERSON_RE = re.compile(rf"\b(?:{_FIRST_PERSON}|my)\b", re.IGNORECASE)
_ELLIPSIS_RE = re.compile(
    rf"^(?:dan\s+|terus\s+|lalu\s+)?{_ADVERB}"
    r"(?:mengambil|ngambil|ambil|pindah|ganti|kuliah|kerja|bekerja|magang|tinggal|punya|suka|lahir|umurnya|jurusan|prodi|program\s+studi|semester)\b",
    re.IGNORECASE,
)
_NEW_SUBJECT_RE = re.compile(
    r"\s+(?i:dan|tapi|tetapi|sedangkan|sementara|karena|soalnya)\s+"
    rf"(?=[A-Z][a-z'\-]+\s+(?i:{_ADVERB}{_PERSON_PREDICATE})\b|(?i:{_THIRD_PERSON}|{_FIRST_PERSON})\s)"
)


_ASKS_FOR_A_FACT_RE = re.compile(r"\b(?:apa|siapa|berapa|mana|kapan|what|who|when|where)\b", re.IGNORECASE)
_ASKS_FOR_HELP_RE = re.compile(
    r"\b(?:harus(?:nya)?|sebaiknya|gimana|bagaimana|kenapa|mengapa|salah|should)\b", re.IGNORECASE
)


def asks_for_a_fact(sentence: str) -> bool:
    """Whether a sentence asks for information, and so tells nothing about the speaker.

    "Aku lagi ngerjain proyek apa?" does, "apa yang harus aku lakukan?" is a worry.
    """
    return (
        sentence.rstrip().endswith("?")
        and _ASKS_FOR_A_FACT_RE.search(sentence) is not None
        and _ASKS_FOR_HELP_RE.search(sentence) is None
    )


_FIRST_PERSON_POSSESSIVE_ATTR_RE = re.compile(
    r"^(?:hobi|nama|lengkap|panjang|panggilan|lahir|ultah|umur|usia|jurusan|prodi|program\s+studi|kampus|kuliah|magang|"
    r"pekerjaan|profesi|kerjaan|domisili|asal|rumah|alamat|proyek|projek|target|tujuan|"
    r"rutinitas|kebiasaan|skripsi|studi|kesibukan|kegiatan|aktivitas|peran|posisi|tugas|"
    r"jadwal|minat|kesukaan|rencana|impian|cita-cita)ku$",
    re.IGNORECASE,
)
_FIRST_PERSON_POSSESSIVE_CLAUSE_RE = re.compile(
    rf"^{_LEAD_IN}(?:(?:nama\s+)?(?:lengkap|panjang|panggilan)|(?:tanggal|tgl\.?)\s+lahir|ulang\s*tahun|ultah|umur|usia|"
    r"hobi|nama|jurusan|prodi|program\s+studi|"
    r"kampus|kuliah|magang|pekerjaan|profesi|kerjaan|domisili|asal|rumah|alamat|proyek|projek|"
    r"target|tujuan|rutinitas|kebiasaan|skripsi|studi|kesibukan|kegiatan|aktivitas|peran|posisi|"
    r"tugas|jadwal|minat|kesukaan|rencana|impian)ku\b",
    re.IGNORECASE,
)


def find_named_subject(clause: str, known_names: Iterable[str] = ()) -> Optional[str]:
    """Name of the person a clause is about, when the clause starts with that name."""
    for name in sorted(known_names, key=len, reverse=True):
        # "Cinta lagi sakit" is about the person, "cinta memang rumit" is not
        if re.match(rf"{_LEAD_IN}(?:{_RELATION}\s+)?{re.escape(name)}\b", clause, re.IGNORECASE) and mentions(clause, name):
            return name
    match = _NAMED_SUBJECT_RE.match(clause) or _CLEFT_SUBJECT_RE.search(clause)
    if match is None:
        return None
    first = match.group("name").split()[0].lower()
    if first in _NOT_A_PERSON or re.fullmatch(_RELATION, first) or _FIRST_PERSON_POSSESSIVE_ATTR_RE.fullmatch(first):
        return None
    if len(first) > 6 and first.endswith("nya"):  # "Enaknya", "Harusnya"; "Anya" and "Sonya" are names
        return None
    return match.group("name")


def split_by_subject(clause: str) -> list[str]:
    """Split "aku kuliah dan Cici kerja" so that each part has its own subject."""
    return [part.strip() for part in _NEW_SUBJECT_RE.split(clause) if part.strip()]


@dataclass(frozen=True)
class ClauseSubject:
    """``name`` is empty when the subject is another person who was not named."""

    is_speaker: bool
    name: Optional[str] = None


def find_clause_subject(
    clause: str,
    *,
    speaker_names: Sequence[str],
    known_names: Iterable[str] = (),
    previous: Optional[ClauseSubject] = None,
) -> Optional[ClauseSubject]:
    """Grammatical subject of one clause, or None when it is not clear."""
    name = find_named_subject(clause, known_names)
    if name is not None:
        if name_tokens(name) & name_tokens(*speaker_names):
            return ClauseSubject(True)
        return ClauseSubject(False, name)
    plain = _PLAIN_SUBJECT_RE.match(clause)
    if plain is not None:
        if plain.group("first"):
            return ClauseSubject(True)
        if plain.group("relation"):
            return ClauseSubject(False, plain.group("relation").lower())
        return ClauseSubject(False, previous.name if previous and not previous.is_speaker else None)
    if _FIRST_PERSON_POSSESSIVE_CLAUSE_RE.match(clause):
        return ClauseSubject(True)
    if previous is not None and _ELLIPSIS_RE.match(clause) and not _HAS_FIRST_PERSON_RE.search(clause):
        return previous
    return None


# ----------------------------------------------------------------------
# Whole statement
# ----------------------------------------------------------------------

_CORRECTION_RE = re.compile(
    r"^\s*(?:eh|oh)?[\s,]*(?:bukan|salah|keliru|ralat|koreksi|maksudku)\b|\bbukan\b[^.!?]{2,60}\b(?:tapi|melainkan)\b",
    re.IGNORECASE,
)
_CONJECTURE_RE = re.compile(
    r"\b(?:kayaknya|kayanya|sepertinya|mungkin|barangkali|jangan-jangan|aku\s+kira|entah|kemungkinan)\b",
    re.IGNORECASE,
)
_OPINION_RE = re.compile(
    r"\b(?:menurut\s*(?:ku|\s+(?:aku|saya|gue))|aku\s+(?:rasa|pikir)|kurasa|bagiku)\b", re.IGNORECASE
)
_HEARSAY_RE = re.compile(
    r"\b(?:katanya|dengar-dengar|denger-denger|(?:aku|saya|gue)\s+(?:dengar|denger)|gosipnya|kabarnya|"
    r"kata\s+(?:si\s+)?(?P<who>[A-Za-z]{3,24}))\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(rf"\b{_TIME}\b", re.IGNORECASE)


@dataclass(frozen=True)
class StatementManner:
    stance: Stance
    basis: Basis
    heard_from: Optional[str]
    about_time: Optional[str]


def read_manner(text: str) -> StatementManner:
    """Fact, opinion, conjecture or correction; first hand or hearsay; and about when."""
    if _CORRECTION_RE.search(text):
        stance = Stance.CORRECTION
    elif _CONJECTURE_RE.search(text):
        stance = Stance.CONJECTURE
    elif _OPINION_RE.search(text):
        stance = Stance.OPINION
    else:
        stance = Stance.FACT
    heard = _HEARSAY_RE.search(text)
    who = heard.group("who") if heard else None
    when = _TIME_RE.search(text)
    return StatementManner(
        stance=stance,
        basis=Basis.HEARSAY if heard else Basis.FIRSTHAND,
        heard_from=who[:1].upper() + who[1:] if who else None,
        about_time=re.sub(r"\s+", " ", when.group(0)).lower() if when else None,
    )


def attribute_statement(
    text: str,
    *,
    speaker: Optional[str],
    speaker_id: str,
    speaker_names: Sequence[str] = (),
    known_names: Iterable[str] = (),
    said_at: str = "",
    speaker_confidence: float = 1.0,
) -> StatementAttribution:
    """Attribute one message. ``subjects`` lists only people the text clearly talks about."""
    known = list(known_names)
    own = [n for n in (speaker, *speaker_names) if n]
    subjects: list[str] = []
    previous: Optional[ClauseSubject] = None
    for clause in re.split(r"[.!?;,\n]+", text):
        for part in split_by_subject(clause.strip()):
            found = find_clause_subject(
                part, speaker_names=own, known_names=known, previous=previous
            )
            if found is None:
                continue
            previous = found
            name = (speaker or "pembicara") if found.is_speaker else found.name
            if name and name not in subjects:
                subjects.append(name)
    manner = read_manner(text)
    return StatementAttribution(
        speaker=speaker,
        speaker_id=speaker_id,
        subjects=tuple(subjects[:4]),
        stance=manner.stance,
        basis=manner.basis,
        heard_from=manner.heard_from,
        about_time=manner.about_time,
        said_at=said_at,
        speaker_confidence=speaker_confidence,
    )
