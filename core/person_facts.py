"""Reads lasting facts about somebody: "dia suka kopi", "orangnya pemalu" (M5.6.2).

Names and relationships are read elsewhere, and what happened belongs in a story: "kemarin
Cinta beli kopi" gives no fact. Religion, health, descent and addresses are left out too,
because nobody should have those on file for having been mentioned. As with names, finding
nothing is better than guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

from core.birth_dates import parse_birth_date
from core.person_names import (
    ROLE_OF_ME,
    THEM,
    NameKind,
    alternation_of,
    is_about_something_else,
    is_told_as_fact,
    mention_spans,
    person_in,
    told_sentences,
)

_MAX_WORDS = 9


@dataclass(frozen=True)
class FactStatement:
    """``text`` leaves the person out: "suka kopi susu".

    A later fact with the same ``topic`` takes the place of this one. ``about`` and
    ``about_relation`` are empty when the sentence says "dia". ``fact_key`` and
    ``fact_value`` hold the canonical structured attribute (e.g. ``education.major`` /
    ``Kesehatan Masyarakat``) when applicable.
    """

    text: str
    topic: str
    start: int
    end: int
    about: Optional[str] = None
    about_relation: Optional[str] = None
    kind: Optional[NameKind] = None  # always None, a fact is no kind of name
    fact_key: str = ""
    fact_value: str = ""


_NOT = r"(?:nggak|ngga|enggak|engga|gak|ga|tidak|tdk|kurang)"
_DEGREE = r"(?:paling|sangat|lumayan|agak|terlalu|begitu|selalu|masih|udah|sudah)"
_VERY = r"(?:banget|bgt|bngt|sekali|berat)"
_MONTH = (
    r"(?:jan(?:uari)?|feb(?:ruari)?|mar(?:et)?|apr(?:il)?|mei|jun[ei]?|jul[iy]?|agu(?:stus)?|ags|sep(?:tember)?|"
    r"okt(?:ober)?|nov(?:ember)?|des(?:ember)?)"
)
_DATE = rf"\d{{1,2}}\s*(?:{_MONTH}\b|[/\-]\s*(?:\d{{1,2}}\b|{_MONTH}\b)).*"
_PLACE = r"(?-i:[A-Z][\w'\-]+(?:\s+[A-Z][\w'\-]+){0,2})"
_LIKING = r"(?:suka|doyan|demen|gemar|hobi|benci|fans|penggemar)"
_STUDYING = r"(?:kuliah|sekolah)"
_STUDY_MAJOR_NOUN = r"(?:jurusan|prodi|program\s+studi)"
_WORKING = r"(?:kerja|bekerja|magang|ngajar|mengajar|jualan)"
_SEMESTER_NUM = (
    r"(?:\d{1,2}|dua\s+belas|tiga\s+belas|empat\s+belas|satu|dua|tiga|empat|lima|enam|tujuh|delapan|"
    r"sembilan|sepuluh|sebelas|pertama|kesatu|kedua|ketiga|keempat|kelima|keenam|ketujuh|kedelapan|"
    r"kesembilan|kesepuluh|kesebelas)"
)
_SEMESTER_WORDS: dict[str, int] = {
    "satu": 1, "pertama": 1, "kesatu": 1,
    "dua": 2, "kedua": 2,
    "tiga": 3, "ketiga": 3,
    "empat": 4, "keempat": 4,
    "lima": 5, "kelima": 5,
    "enam": 6, "keenam": 6,
    "tujuh": 7, "ketujuh": 7,
    "delapan": 8, "kedelapan": 8,
    "sembilan": 9, "kesembilan": 9,
    "sepuluh": 10, "kesepuluh": 10,
    "sebelas": 11, "kesebelas": 11,
    "dua belas": 12, "tiga belas": 13, "empat belas": 14,
}
_TRAITS = (
    r"(?:pemalu|pendiam|cerewet|bawel|penyabar|sabar|ramah|rajin|humoris|introvert|ekstrovert|ekstrover|"
    r"perfeksionis|periang|ceria|pemberani|penakut|mandiri|manja|pelupa|romantis|kalem|jutek|galak|pinter|pintar|"
    r"cerdas|kreatif|tegas|lembut|setia|jail|usil|polos|dewasa|sensitif|cuek)"
)
_COUNT = r"(?:(?:seekor|seorang|satu|dua|tiga|empat|lima|\d+|banyak|beberapa)\s+)?"

_IMPLICIT_STUDY_MAJOR_AFTER_PLACE_RE = re.compile(
    r"^(?:(?:masih|sedang|lagi)\s+)?(?:ambil|ngambil|mengambil|masuk|pilih|memilih)\s+"
    r"(?!(?:apa|mana|keputusan|cuti|libur|uang|barang|waktu|kesempatan|risiko|resiko|foto|gambar)\b)"
    r"(?P<val>[A-Za-z][A-Za-z\s&\-]{2,60})$",
    re.IGNORECASE,
)
_COMBINED_STUDY_RE = re.compile(
    rf"^(?P<place>(?:masih\s+)?{_STUDYING}(?:nya)?\s+(?:S[123]\s+)?di\s+\S.+?)\s+"
    rf"(?P<major>(?:(?:ambil|ngambil|mengambil|masuk|pilih|memilih)\s+)?{_STUDY_MAJOR_NOUN}(?:nya)?\s+"
    r"(?:(?:adalah|yaitu)\s+)?(?!(?:apa|mana)\b).+)$",
    re.IGNORECASE,
)

# ``key`` tells apart what is said about the same topic
_PREDICATES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (topic, re.compile(pattern, re.IGNORECASE))
    for topic, pattern in (
        ("likes", rf"(?:{_NOT}\s+)?(?:{_DEGREE}\s+)*(?:{_NOT}\s+)?{_LIKING}(?:nya)?\s+(?P<sama>(?:{_VERY}\s+)?"
                  rf"(?:sama|dengan|dgn|ama)\s+)?(?:(?:{_VERY}|makan|minum)\s+)*(?P<key>.+)"),
        ("study_place", rf"(?:masih\s+)?{_STUDYING}(?:nya)?\s+(?:S[123]\s+)?di\s+(?!(?:mana|sini|sana|situ)\b).+"),
        ("study_place", r"(?:(?:udah|sudah|baru)\s+)?(?:pindah|ganti)\s+(?:kuliah|kampus|universitas|univ|sekolah)\s+(?:ke|di)\s+(?!(?:mana|sini|sana|situ)\b).+"),
        ("study_major", rf"(?:masih\s+)?(?:{_STUDYING}\s+)?(?:(?:ambil|ngambil|mengambil|masuk|pilih|memilih)\s+)?{_STUDY_MAJOR_NOUN}(?:nya)?\s+(?:(?:adalah|yaitu)\s+)?(?!(?:apa|mana)\b).+"),
        ("study_major", rf"(?:(?:udah|sudah|baru)\s+)?(?:pindah|ganti)\s+{_STUDY_MAJOR_NOUN}\s+(?:ke|jadi|menjadi)\s+(?!(?:apa|mana)\b).+"),
        ("study_semester", rf"(?:(?:udah|sudah|masih|baru|naik\s+ke|masuk(?:\s+ke)?)\s+)?semester(?:nya)?\s+(?:ke[\s-]?)?{_SEMESTER_NUM}"),
        ("study_place", r"(?:masih\s+)?(?:mahasiswa|mahasiswi|anak)\s+(?:jurusan|fakultas|SMA|SMK|SMP|kuliahan)\b.*"),
        ("work", rf"(?:masih\s+)?{_WORKING}\s+(?:di|sebagai|jadi)\s+.+|(?:kerjaan|pekerjaan|profesi|kerja)nya\s+.+"),
        ("origin", rf"(?:asli|asal|berasal)(?:nya)?\s+(?:dari\s+)?{_PLACE}$|(?:orang|anak)\s+{_PLACE}$|lahir\s+di\s+{_PLACE}$"),
        ("residence", rf"(?:tinggal|ngekos|domisili)(?:nya)?\s+di\s+{_PLACE}$|(?:rumah|kos|kost)nya\s+di\s+{_PLACE}$"),
        ("birthday", rf"(?:ulang\s*tahun|ultah|lahir)(?:nya)?\s+(?:(?:itu|pada|di|setiap|tiap|tanggal|tgl\.?)\s+)*{_DATE}"),
        ("age", r"(?:umur|usia)(?:nya)?\s+(?:(?:udah|sudah|baru|masih|sekarang)\s+)*\d{1,2}(?:\s*(?:tahun|thn|th))?$"),
        ("trait", rf"(?:{_NOT}\s+)?(?:(?:{_DEGREE}|cukup|super|gampang)\s+)*(?P<key>{_TRAITS})(?:\s+(?:{_VERY}|dan\s+{_TRAITS}))?$"),
        ("has", rf"punya\s+{_COUNT}(?P<key>kucing|anjing|hamster|kelinci|burung|ikan|adik|adek|kakak|abang|saudara|kembaran|"
                r"motor|mobil|usaha|toko|kafe|warung)\b.*"),
        ("skill", rf"(?:jago|mahir|pinter|pintar)\s+(?:{_VERY}\s+)?(?:(?:main|bahasa)\s+)?(?P<key>masak|nyanyi|gambar|nulis|nari|dance|"
                  r"coding|ngoding|motret|renang|berenang|basket|bola|futsal|badminton|voli|catur|gitar|piano|biola|drum|inggris|"
                  r"jepang|korea|jerman|prancis|arab|mandarin|matematika|fisika|kimia)\b.*"),
    )
)
# "Orangnya ..." and "anaknya ..." describe somebody in any words
_DESCRIPTION_RE = re.compile(
    rf"(?:{_NOT}\s+)?(?!(?:lagi|lg|sedang|udah|sudah|belum|mau|di|ada|yang|yg|nggak|gak|siapa|mana|itu|ini|sama|dari|ke|aku|saya)\b)"
    r"(?P<key>[^\W\d][\w'\-]*)(?:\s+[\w'\-]+){0,4}$",
    re.IGNORECASE,
)
_DESCRIBED_RE = re.compile(r"\b(?:orang|anak|sifat)nya(?:\s+(?:itu|tuh|emang|memang|sih|tipe))*\s*$", re.IGNORECASE)

# "Hobi Cinta melukis", "makanan favoritnya seblak", "Prodi Cici Kesehatan Masyarakat"
_OWN = (
    r"(?:hobi|tanggal\s+lahir|tgl\.?\s+lahir|ulang\s*tahun|ultah|umur|usia|asal|jurusan|prodi|program\s+studi|kampus|universitas|univ|semester|zodiak|"
    r"(?:makanan|minuman|warna|lagu|film|buku|band|penyanyi|artis|aktor|hewan|musik|genre|jajanan|camilan|cemilan)"
    r"\s+(?:favorit|kesukaan|kesayangan))"
)
_OWN_VALUES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("hobi", "likes", re.compile(r"(?!(?:apa|sama)\b)(?P<key>.+)", re.IGNORECASE)),
    ("tanggal lahir", "birthday", re.compile(rf"(?:(?:itu|pada|di|tanggal|tgl\.?)\s+)*{_DATE}", re.IGNORECASE)),
    ("tgl lahir", "birthday", re.compile(rf"(?:(?:itu|pada|di|tanggal|tgl\.?)\s+)*{_DATE}", re.IGNORECASE)),
    ("tgl. lahir", "birthday", re.compile(rf"(?:(?:itu|pada|di|tanggal|tgl\.?)\s+)*{_DATE}", re.IGNORECASE)),
    ("ulang", "birthday", re.compile(rf"(?:(?:pada|setiap|tiap|tanggal|tgl\.?)\s+)*{_DATE}", re.IGNORECASE)),
    ("ultah", "birthday", re.compile(rf"(?:(?:pada|setiap|tiap|tanggal|tgl\.?)\s+)*{_DATE}", re.IGNORECASE)),
    ("umur", "age", re.compile(r"(?:(?:udah|sudah|baru|masih)\s+)*\d{1,2}(?:\s*(?:tahun|thn|th))?$", re.IGNORECASE)),
    ("usia", "age", re.compile(r"(?:(?:udah|sudah|baru|masih)\s+)*\d{1,2}(?:\s*(?:tahun|thn|th))?$", re.IGNORECASE)),
    ("asal", "origin", re.compile(rf"(?:dari\s+)?{_PLACE}$", re.IGNORECASE)),
    ("jurusan", "study_major", re.compile(r"(?!(?:apa|mana)\b).+", re.IGNORECASE)),
    ("prodi", "study_major", re.compile(r"(?!(?:apa|mana)\b).+", re.IGNORECASE)),
    ("program studi", "study_major", re.compile(r"(?!(?:apa|mana)\b).+", re.IGNORECASE)),
    ("kampus", "study_place", re.compile(r"(?!(?:apa|mana)\b).+", re.IGNORECASE)),
    ("universitas", "study_place", re.compile(r"(?!(?:apa|mana)\b).+", re.IGNORECASE)),
    ("univ", "study_place", re.compile(r"(?!(?:apa|mana)\b).+", re.IGNORECASE)),
    ("semester", "study_semester", re.compile(rf"(?:(?:udah|sudah|masih|baru|ke[\s-]?)\s+)*{_SEMESTER_NUM}$", re.IGNORECASE)),
    ("zodiak", "zodiac", re.compile(r"[A-Za-z]+$")),
)

_LEAD_IN = (
    r"(?:(?:eh|oh|ya|iya|jadi|terus|trus|nah|btw|fyi|dan|tapi|soalnya|karena|kan|ternyata|sebenarnya|sebenernya|"
    r"sekarang|emang|memang|oh\s+iya|asal\s+kamu\s+(?:tahu|tau))[\s,]+)*"
)
_FILLER = (
    r"(?:\s+(?:itu|tuh|ini|kan|juga|jg|emang|memang|sih|tipe(?:nya)?|termasuk|sebenarnya|sebenernya|sekarang|ternyata|"
    r"dari\s+(?:dulu|kecil)|(?:tipe\s+)?orang\s+yang|orangnya|anaknya|sifatnya))*\s+"
)
_LINK = r"(?:(?:itu|tuh|adalah|ya|yaitu|sih|sekarang)\s+|[:=]\s*)*"
_CLAUSE_RE = re.compile(
    r"[,;()]|\s-\s|\b(?:tapi|tetapi|namun|sedangkan|sementara|terus|trus|karena|soalnya|padahal|makanya)\b|"
    rf"\b(?:dan|serta)\b(?=\s+(?:(?:juga|sekarang|udah|sudah|masih)\s+)*(?:{THEM}|(?:{_NOT}\s+)?(?:{_LIKING}|{_STUDYING}|{_WORKING}|"
    r"ambil|ngambil|mengambil|masuk|pindah|ganti|jurusan|prodi|program\s+studi|semester|punya|tinggal|jago|"
    r"orangnya|anaknya|umurnya|hobinya|jurusannya|prodinya|kampusnya))\b)",
    re.IGNORECASE,
)

_NOT_LASTING_RE = re.compile(
    r"\b(?:kemarin|kmrn|tadi|barusan|semalam|besok|lusa|nanti|ntar|(?:hari|malam|pagi|siang|sore)\s+ini|"
    r"(?:minggu|bulan|tahun)\s+(?:ini|depan|lalu|kemarin)|sempat|sempet|pernah|sebentar|dulu|dulunya|lagi|lg|sedang|mau|"
    r"pengen|pengin|ingin|akan|bakal|belum|batal|mulai|kayaknya|kayanya|sepertinya|mungkin|kali|apa|gimana|kapan)\b",
    re.IGNORECASE,
)
_ABOUT_US_RE = re.compile(
    r"\b(?:aku|ak|aq|saya|sy|gue|gw|gua|kamu|kmu|lu|lo|kita|kami|"
    r"(?!(?:buku|suku|kuku|paku|siku|laku|perilaku|beku|kaku|saku|bangku|maku)\b)[a-z]{3,}ku)\b",
    re.IGNORECASE,
)
_PRIVATE_RE = re.compile(
    r"\b(?:islam|muslim\w*|kristen|katolik|protestan|hindu|buddha|budha|konghucu|ateis|agama\w*|sakit|penyakit\w*|alergi\w*|"
    r"depresi|anxiety|bipolar|autis\w*|hamil|difabel|cacat|hiv|kanker|diabetes|asma|keturunan|suku|gay|lesbi\w*|biseks\w*|"
    r"homo\w*)\b",
    re.IGNORECASE,
)
_DESCENT_RE = re.compile(
    r"^(?:orang|anak)\s+(?:jawa|sunda|batak|minang|padang|betawi|bugis|madura|tionghoa|cina|china|chinese|papua|dayak|ambon|"
    r"arab|india|pak|bu|bapak|ibu)\b",
    re.IGNORECASE,
)
_ADDRESS_RE = re.compile(r"\b(?:jl|jln|jalan|gang|gg|blok|komplek|kompleks|perumahan|rt|rw)\b", re.IGNORECASE)
# "Suka marah" is about a mood between people, and "suka sama Budi" about a crush
_NO_LIKING_RE = re.compile(
    r"^(?:dia|mereka|orang|cowok|cewek|seseorang|marah\S*|ngambek\S*|nangis\S*|bohong\S*|boong\S*|telat|lupa\S*|cuek|galau|"
    r"sedih|selingkuh|ngilang|ngajak\S*|nanya\S*|bikin|bilang|gitu|begitu|banget|sekali|kepikiran|minta\S*|nyuruh\S*|ngomel\S*|maksa|"
    r"diem\S*|diam\S*|tiba-tiba|sendiri\S*|kesel|kesal|males|malas|bete|baper|curiga\S*|cemburu\S*|manggil\S*|panggil\S*|dipanggil\S*|"
    r"ng?asih|kasih|bawain|bantuin|nemenin|kalau|kalo|sama|aja|juga|sih|ya)\b",
    re.IGNORECASE,
)
_HEARSAY_RE = re.compile(
    r"\b(?:kata\s+\w+|katanya|(?:dengar|denger)(?:-(?:dengar|denger))?|gosipnya|kabarnya|menurut\s*\w+|dibilang|dikira)\b",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"\s*(?P<last>(?:dan|sama|atau)\s+)?[\w'\-]+(?:\s+[\w'\-]+){0,2}\s*[.!]*$", re.IGNORECASE)
_TAIL_RE = re.compile(
    r"(?:[\s,]+(?:sih|kok|lho|loh|deh|dong|ya|yah|kan|tuh|nih|hehe\w*|haha\w*|wkwk\w*|btw|gitu|gtu|pokoknya|juga|jg|aja|lagi))+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Grammar:
    subject: re.Pattern[str]
    own: re.Pattern[str]


@lru_cache(maxsize=64)
def _grammar(known: str) -> _Grammar:
    somebody = rf"(?:(?P<role>{ROLE_OF_ME})(?:\s+(?:si\s+)?(?:{known}))?|(?P<name>(?:si\s+)?(?:{known})))"
    return _Grammar(
        subject=re.compile(rf"\W*{_LEAD_IN}(?:(?P<them>{THEM}|ia|anaknya|sifatnya)|{somebody})(?!\w)", re.IGNORECASE),
        own=re.compile(
            rf"\W*{_LEAD_IN}(?P<noun>{_OWN})(?:nya(?:\s+(?:{THEM}|{somebody}))?|\s+(?:{THEM}|{somebody.replace('?P<role>', '?P<role2>').replace('?P<name>', '?P<name2>')}))"
            rf"\s+{_LINK}(?P<value>\S.*)$",
            re.IGNORECASE,
        ),
    )


def _tidy(text: str) -> str:
    return _TAIL_RE.sub("", re.sub(r"\s+", " ", text).strip(" .!?,;:\"'")).strip()


def _key(text: str) -> str:
    return re.sub(rf"\b{_VERY}\b|[^\w\s]", "", text.lower()).strip()


def _is_wanted(text: str) -> bool:
    return (
        0 < len(text.split()) <= _MAX_WORDS
        and not _NOT_LASTING_RE.search(text)
        and not _ABOUT_US_RE.search(text)
        and not _PRIVATE_RE.search(text)
    )


PERSON_FACT_LABELS_ID: dict[str, str] = {
    "education.institution": "Institusi",
    "education.major": "Program Studi",
    "education.current_semester": "Semester",
    "work.role": "Pekerjaan",
    "profile.origin": "Asal",
    "profile.location": "Domisili",
    "profile.birth_date": "Tanggal Lahir",
    "profile.birthday": "Ulang Tahun",
    "profile.age": "Usia",
    "profile.zodiac": "Zodiak",
    "profile.hobbies": "Hobi",
}

SINGLETON_PERSON_FACT_KEYS: frozenset[str] = frozenset(
    {
        "education.institution",
        "education.major",
        "education.current_semester",
        "work.role",
        "profile.origin",
        "profile.location",
        "profile.birth_date",
        "profile.birthday",
        "profile.age",
        "profile.zodiac",
    }
)

_INST_VALUE_RE = re.compile(
    r"^(?:(?:masih|udah|sudah|baru)\s+)?"
    r"(?:(?:kuliah|sekolah)(?:nya)?\s+(?:S[123]\s+)?di|"
    r"(?:pindah|ganti)\s+(?:kuliah|kampus|universitas|univ|sekolah)\s+(?:ke|di)|"
    r"(?:kampus|universitas|univ)nya|"
    r"(?:mahasiswa|mahasiswi|anak))\s+(?P<val>.+)$",
    re.IGNORECASE,
)
_MAJOR_VALUE_RE = re.compile(
    r"^(?:(?:masih|udah|sudah|baru)\s+)?"
    r"(?:(?:kuliah|sekolah)\s+)?"
    r"(?:(?:ambil|ngambil|mengambil|masuk|pilih|memilih|pindah|ganti)\s+)?"
    r"(?:jurusan|prodi|program\s+studi)(?:nya)?\s+"
    r"(?:(?:ke|jadi|menjadi|di|adalah|yaitu)\s+)?(?P<val>.+)$",
    re.IGNORECASE,
)
_SEM_VALUE_RE = re.compile(
    rf"semester(?:nya)?\s+(?:(?:ke[\s-]?|udah|sudah|masih|baru)\s+)*(?P<sem>{_SEMESTER_NUM})",
    re.IGNORECASE,
)
_ORIGIN_VALUE_RE = re.compile(
    r"^(?:(?:asli|asal|berasal)(?:nya)?\s+(?:dari\s+)?|(?:orang|anak)\s+|lahir\s+di\s+)(?P<val>.+)$",
    re.IGNORECASE,
)
_RESIDENCE_VALUE_RE = re.compile(
    r"^(?:(?:tinggal|ngekos|domisili)(?:nya)?\s+di\s+|(?:rumah|kos|kost)nya\s+di\s+)(?P<val>.+)$",
    re.IGNORECASE,
)
_BIRTHDAY_VALUE_RE = re.compile(
    r"^(?:(?:tanggal|tgl\.?)\s+lahir|ulang\s*tahun|ultah|lahir)(?:nya)?\s+(?:(?:itu|pada|di|setiap|tiap|tanggal|tgl\.?)\s+)*(?P<val>.+)$",
    re.IGNORECASE,
)
_AGE_VALUE_RE = re.compile(
    r"^(?:umur|usia)(?:nya)?\s+(?:(?:udah|sudah|baru|masih|sekarang)\s+)*(?P<val>\d{1,2}(?:\s*(?:tahun|thn|th))?)$",
    re.IGNORECASE,
)
_WORK_OWN_VALUE_RE = re.compile(r"^(?:kerjaan|pekerjaan|profesi|kerja)nya\s+(?P<val>.+)$", re.IGNORECASE)
_HOBBY_VALUE_RE = re.compile(r"^hobi(?:nya)?\s+(?P<val>.+)$", re.IGNORECASE)
_ZODIAC_VALUE_RE = re.compile(r"^zodiak(?:nya)?\s+(?P<val>.+)$", re.IGNORECASE)
_FAV_VALUE_RE = re.compile(
    r"^(?:\w+\s+(?:favorit|kesukaan|kesayangan))(?:nya)?\s+(?P<val>.+)$",
    re.IGNORECASE,
)


def canonical_person_fact(topic: str, text: str) -> tuple[str, str]:
    """Map ``(topic, text)`` to a canonical ``(fact_key, fact_value)`` consistent with CASSANDRA keys."""
    clean_text = _tidy(text)
    if not clean_text:
        return "", ""
    t = (topic or "").strip().lower()
    if t == "study_place":
        m = _INST_VALUE_RE.match(clean_text)
        return "education.institution", (m.group("val").strip() if m else clean_text)
    if t == "study_major":
        m = _MAJOR_VALUE_RE.match(clean_text)
        return "education.major", (m.group("val").strip() if m else clean_text)
    if t == "study_semester":
        m = _SEM_VALUE_RE.search(clean_text)
        if m:
            raw = re.sub(r"\s+", " ", m.group("sem").strip().lower())
            num = int(raw) if raw.isdigit() else _SEMESTER_WORDS.get(raw)
            if num is not None and 1 <= num <= 14:
                return "education.current_semester", f"Semester {num}"
        return "education.current_semester", clean_text
    if t == "work":
        m = _WORK_OWN_VALUE_RE.match(clean_text)
        return "work.role", (m.group("val").strip() if m else clean_text)
    if t == "origin":
        m = _ORIGIN_VALUE_RE.match(clean_text)
        return "profile.origin", (m.group("val").strip() if m else clean_text)
    if t == "residence":
        m = _RESIDENCE_VALUE_RE.match(clean_text)
        return "profile.location", (m.group("val").strip() if m else clean_text)
    if t == "birthday":
        m = _BIRTHDAY_VALUE_RE.match(clean_text)
        raw_date = m.group("val").strip() if m else clean_text
        parsed = parse_birth_date(raw_date, allow_without_year=True)
        if parsed is not None:
            return parsed.memory_key, parsed.iso_value
        return "", ""
    if t == "age":
        m = _AGE_VALUE_RE.match(clean_text)
        return "profile.age", (m.group("val").strip() if m else clean_text)
    if t == "zodiac":
        m = _ZODIAC_VALUE_RE.match(clean_text)
        return "profile.zodiac", (m.group("val").strip() if m else clean_text)
    if t.startswith("favourite:"):
        kind = t.split(":", 1)[1].strip()
        m = _FAV_VALUE_RE.match(clean_text)
        return f"preference.favorite_{kind}", (m.group("val").strip() if m else clean_text)
    if t.startswith("likes:"):
        m = _HOBBY_VALUE_RE.match(clean_text)
        if m:
            return "profile.hobbies", m.group("val").strip()
        return "preference.likes", clean_text
    if t.startswith("trait:"):
        return "profile.trait", clean_text
    if t.startswith("skill:"):
        return "profile.skill", clean_text
    if t.startswith("has:"):
        return "profile.has", clean_text
    return "", clean_text


def _read_predicate(words: str, *, is_description: bool) -> Optional[tuple[str, str]]:
    """``(text, topic)`` of what is said about the subject."""
    said = _tidy(words)
    if not _is_wanted(said):
        return None
    for topic, pattern in _PREDICATES:
        match = pattern.fullmatch(said)
        if match is None:
            continue
        key = match.groupdict().get("key")
        if topic == "likes" and (
            _NO_LIKING_RE.match(key or "") or (match.group("sama") and re.match(r"[A-Z]", key or ""))
        ):
            return None
        if (topic == "origin" and _DESCENT_RE.match(said)) or (topic == "residence" and _ADDRESS_RE.search(said)):
            return None
        if topic == "birthday":
            bm = _BIRTHDAY_VALUE_RE.match(said)
            if parse_birth_date(bm.group("val").strip() if bm else said, allow_without_year=True) is None:
                return None
        return said, f"{topic}:{_key(key)}" if key else topic
    if is_description and (match := _DESCRIPTION_RE.fullmatch(said)):
        return said, f"trait:{_key(match.group('key'))}"
    return None


def _read_predicates(words: str, *, is_description: bool) -> list[tuple[str, str]]:
    """Return one or more ``(text, topic)`` facts from a single clause.

    Combined education phrases like ``"kuliah di UNNES prodi Kesehatan Masyarakat"``
    are separated into distinct ``study_place`` and ``study_major`` facts so each
    attribute persists and updates independently.
    """
    said = _tidy(words)
    combined = _COMBINED_STUDY_RE.fullmatch(said)
    if combined is not None:
        place = _read_predicate(combined.group("place"), is_description=False)
        major = _read_predicate(combined.group("major"), is_description=False)
        if place is not None and major is not None:
            return [place, major]
    single = _read_predicate(words, is_description=is_description)
    return [single] if single is not None else []


def topic_of(text: str) -> str:
    """What a fact such as "suka kopi" is about. Empty for any other note."""
    read = _read_predicate(text, is_description=False)
    return read[1] if read else ""


def _read_own(noun: str, value: str) -> Optional[tuple[str, str]]:
    said, noun = _tidy(value), re.sub(r"\s+", " ", noun.lower())
    if not _is_wanted(said):
        return None
    for word, topic, pattern in _OWN_VALUES:
        if noun.startswith(word):
            match = pattern.fullmatch(said)
            if match is None:
                return None
            if topic == "birthday" and parse_birth_date(said, allow_without_year=True) is None:
                return None
            key = match.groupdict().get("key")
            return f"{noun}nya {said}", f"{topic}:{_key(key)}" if key else topic
    return f"{noun}nya {said}", f"favourite:{noun.split()[0]}"


def _clauses(sentence: str) -> list[tuple[int, int]]:
    ends = [*_CLAUSE_RE.finditer(sentence), None]
    starts = [0, *(gap.end() for gap in ends if gap)]
    return [(start, gap.start() if gap else len(sentence)) for start, gap in zip(starts, ends)]


def _end_of_list(sentence: str, clauses: Sequence[tuple[int, int]]) -> Optional[int]:
    """Where "kopi, teh, dan cokelat" ends, given the clauses after "kopi"."""
    for start, end in clauses:
        item = _LIST_ITEM_RE.match(sentence[start:end])
        if item is None or _read_predicate(sentence[start:end], is_description=False):
            return None
        if item.group("last"):
            return end
    return None


def read_facts(text: str, *, known_names: Sequence[str] = ()) -> list[FactStatement]:
    """Lasting facts that ``text`` tells about people in ``known_names``, "pacarku", or "dia"."""
    grammar = _grammar(alternation_of(known_names))
    found: list[FactStatement] = []
    for sentence in told_sentences(text):
        rest = text[sentence.start + len(sentence.text) :]
        if _HEARSAY_RE.search(sentence.text) or re.match(r",\s*atau\b", rest, re.IGNORECASE):
            continue
        about: Optional[tuple[Optional[str], Optional[str]]] = None  # of the clause before
        prev_topic: str = ""
        clauses = _clauses(sentence.text)
        for index, (start, end) in enumerate(clauses):
            clause = sentence.text[start:end]
            if not clause.strip():
                continue
            own, subject = grammar.own.match(clause), grammar.subject.match(clause)
            reads: list[tuple[str, str]] = []
            if own is not None:
                groups = own.groupdict()
                about = person_in(groups.get("name") or groups.get("name2"), groups.get("role") or groups.get("role2"))
                one = _read_own(own.group("noun"), own.group("value"))
                reads = [one] if one is not None else []
            elif subject is not None:
                about = person_in(subject.group("name"), subject.group("role"))
                if about[0] and not any(s <= subject.start("name") + 3 for s, _ in mention_spans(clause, about[0])):
                    about = None  # "cinta itu rumit" is about love
                    prev_topic = ""
                    continue
                filler = re.compile(_FILLER, re.IGNORECASE).match(clause, subject.end())
                rest_idx = filler.end() if filler else subject.end()
                is_description = _DESCRIBED_RE.search(clause[:rest_idx]) is not None
                reads = _read_predicates(clause[rest_idx:], is_description=is_description)
                if not reads and prev_topic == "study_place":
                    bare_after_subj = _tidy(clause[rest_idx:])
                    m_imp = _IMPLICIT_STUDY_MAJOR_AFTER_PLACE_RE.fullmatch(bare_after_subj)
                    if m_imp and _is_wanted(m_imp.group("val")):
                        reads = [(f"mengambil jurusan {m_imp.group('val').strip()}", "study_major")]
            elif about is not None:
                # "Cinta suka kopi, nggak suka teh": the subject carries over
                bare = re.sub(r"^\s*(?:(?:dan|juga|jg|emang|memang|sekarang)\s+)+", "", clause, flags=re.IGNORECASE)
                reads = _read_predicates(bare, is_description=False)
                if not reads and prev_topic == "study_place":
                    m_imp = _IMPLICIT_STUDY_MAJOR_AFTER_PLACE_RE.fullmatch(_tidy(bare))
                    if m_imp and _is_wanted(m_imp.group("val")):
                        reads = [(f"mengambil jurusan {m_imp.group('val').strip()}", "study_major")]
                if not reads:
                    about = None
                    prev_topic = ""
            if not reads or about is None:
                continue
            prev_topic = reads[-1][1]
            for read in reads:
                cur_end = end
                if read[1].startswith("likes:") and any(mention_spans(read[0], name) for name in known_names):
                    continue  # whom somebody likes is no taste
                if read[1].startswith("likes:") and (last := _end_of_list(sentence.text, clauses[index + 1 :])):
                    more = _tidy(sentence.text[end:last])
                    read, cur_end = (f"{read[0]}, {more}", read[1]), last
                begins, ends = sentence.start + start, sentence.start + cur_end
                if not is_told_as_fact(sentence.text, start, cur_end) or (
                    about == (None, None) and is_about_something_else(text[:begins], known_names=known_names)
                ):
                    continue
                fact_key, fact_value = canonical_person_fact(read[1], read[0])
                found.append(
                    FactStatement(
                        read[0],
                        read[1],
                        begins,
                        ends,
                        about[0],
                        about[1],
                        fact_key=fact_key,
                        fact_value=fact_value,
                    )
                )
    return found
