"""Reads whom somebody introduces, and what they say about the names of that person (M5.6.2).

"Aku punya pacar namanya Cinta" introduces somebody. "Orang-orang biasa manggil dia Cinta"
tells a common name, "aku manggil dia Cici" a name only the speaker uses, and "nama
lengkapnya Cinta Dina Puspita" the full name. They mean different things, so they are kept
apart from the start. Like ``core.relationships`` this reader finds nothing rather than guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
from typing import Iterable, Optional, Sequence

from core.relationships import RELATION_WORDS, relation_type

MAX_NAME_WORDS = 5


class NameKind(str, Enum):
    INTRODUCED = "introduced_as"  # the name somebody was first mentioned with
    FULL = "full_name"
    COMMON = "common_alias"  # what people in general call them
    NICKNAME = "owner_nickname"  # what the person who tells it calls them
    CHOSEN = "chosen_by_themself"  # how they asked to be called, in their own words


@dataclass(frozen=True)
class NameStatement:
    """``about`` and ``about_relation`` are empty when the sentence says "dia", or nobody.

    ``also`` marks a name besides another one: "kadang aku manggil dia Cicil juga".
    """

    kind: NameKind
    name: str
    start: int
    end: int
    about: Optional[str] = None
    about_relation: Optional[str] = None
    also: bool = False


@dataclass(frozen=True)
class Introduction:
    """Somebody named together with what they are to the speaker: "Cinta adalah pacarku".

    ``is_news`` is set for "kami baru jadian" and "udah putus", which tell that something
    changed, while "temanku Cinta" may only say who is meant.
    """

    name: str
    relationship: str
    start: int
    end: int
    is_news: bool = False


@dataclass(frozen=True)
class RoleMention:
    """"Pacarku", or "punya pacar" when ``is_new``, with or without a name next to it."""

    relationship: str
    start: int
    end: int
    is_new: bool = False


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int


# ----------------------------------------------------------------------
# Words
# ----------------------------------------------------------------------

# Never part of a name, also not at the start of a sentence, where they are capitalised.
_FUNCTION_WORDS = frozenset(
    """aku ak aq saya sy gue gw gua kamu kmu km kau lu lo elo anda dia dianya ia doi si beliau mereka
    kita kami kalian orang org orang2 org2 orangnya orangku seseorang siapa apa apaan apakah mana dimana
    kemana kapan kenapa mengapa gimana bagaimana berapa ini itu tuh nih yang yg sang para gitu gini
    begitu begini dan atau tapi tetapi namun melainkan sedangkan sementara karena krn soalnya sebab
    kalau kalo klo jika seandainya andai misal misalnya umpama agar supaya biar maka jadi jd
    terus trus lalu kemudian sehingga hingga sampai sampe sejak selama ketika saat waktu pas sambil
    setelah sebelum sesudah habis abis meski meskipun walau walaupun padahal makanya di ke dari dr
    pada oleh sama ama sm dengan dgn untuk utk buat bwt bagi tentang ttg soal mengenai sebagai
    seperti kayak kaya kyk ala tanpa tidak tdk nggak ngga enggak gak ga kagak bukan bukanlah belum
    blm jangan jgn tak udah udh sudah sdh telah lagi lg sedang masih msh akan bakal mau pernah sempat
    sempet barusan tadi kemarin kmrn besok lusa nanti ntar sekarang skrg dulu dahulu selalu sering
    seringnya jarang kadang terkadang biasa biasanya umumnya sih dong deh kok ya yah lah kan pun juga
    jg aja saja doang loh lho btw eh oh ah wah duh nah hmm sangat banget bgt sekali agak lumayan cukup
    paling lebih terlalu makin semakin cuma cuman hanya sekadar sekedar ada adalah ialah merupakan
    yaitu yakni punya namanya bernama nama namaku namamu panggilan panggilannya panggilanku dipanggil
    manggil panggil memanggil manggilnya panggilnya memanggilnya kupanggil sebut nyebut disebut
    sebutan julukan semua semuanya setiap beberapa banyak kebanyakan sebagian lain lainnya sendiri
    sayang sayangku bisa dapat harus perlu boleh mungkin barangkali kayaknya kayanya sepertinya pasti tentu emang
    emangnya memang sebenarnya sebenernya ternyata katanya kata akhirnya pokoknya intinya senin
    selasa rabu kamis jumat sabtu halo hai hi hey makasih terima cassandra pengguna user and but who
    from the is are was my her his him them she he they tolong coba ayo yuk lengkapnya aslinya
    panjangnya""".split()
)
# Ordinary vocabulary: part of a name only when it is written with a capital letter.
_ORDINARY_WORDS = frozenset(
    """bila bilang ngomong cerita curhat tanya nanya jawab ngajak ajak minta kasih ngasih beri memberi suka
    sukanya benci kangen rindu marah ngambek sedih senang seneng bahagia nangis ketawa sakit
    sehat capek cape lelah tidur bobo makan minum mandi kerja bekerja magang kuliah sekolah belajar
    main nonton jalan pergi pulang datang dateng ketemu bertemu kenal tahu tau ingat inget lupa pikir
    mikir rasa merasa ngerasa dengar denger lihat liat baca tulis nulis kirim chat telepon nelpon
    nelepon beli jual pakai pake bikin bantu bantuin tunggu nunggu cari nyari mulai selesai berhenti
    lanjut ganti ubah simpan catat hapus tinggal lahir menikah nikah putus jadian pacaran tunangan
    ngobrol bicara cantik ganteng manis imut lucu baik jahat pintar pinter cerdas bodoh goblok tolol
    bego gila pemalu malu pendiam diam cerewet bawel galak judes jutek ramah sabar rajin malas males
    tinggi pendek gemuk gendut kurus besar kecil panjang muda tua baru lama bagus jelek keren hebat
    penting serius santai lembut keras pelan kencang cepat lambat dekat deket jauh mudah susah sulit
    benar bener salah aneh unik khusus spesial special istimewa romantis mesra manja dewasa mandiri
    kesayangan lengkap asli akrab umum resmi pribadi rahasia anak anaknya bayi cewek cowok laki
    perempuan wanita pria mahasiswa mahasiswi siswa murid dokter guru karyawan pegawai rumah kampus
    kantor kelas kota desa hati mata wajah rambut suara hal masalah urusan tugas skripsi proyek
    project motor mobil kucing anjing laptop foto lagu film buku kopi teh hidup dunia umur usia ulang
    jurusan fakultas angkatan semester minggu bulan tahun hari jam menit pagi siang sore malam babi
    monyet bangsat brengsek bajingan sialan kampret mulu melulu berkali begini begitu bareng bersama
    sini sana situ depan belakang dalam luar atas bawah nomor jadwal rapat acara ulangan ujian kado
    hadiah fokus ikut masuk keluar naik turun duduk berdiri lari ketiduran bangun telat terlambat
    kesel kesal kecewa takut bingung cemas khawatir stres stress sibuk hepi happy sad tired busy
    polisi ojek gojek grab taksi tukang satpam ambulans kurir teknisi montir manajer manager kepsek
    kepala ketua panitia pelayan kasir tentara wartawan hakim hrd warga murid penjaga sopir supir
    sahabatan temenan temanan berteman cintaku kesayanganku sesuka secara langsung sebentar
    sempurna seumuran sebaya sejurusan sekampus sekantor sekelas orangtua ortu jengkel gemes gemas
    bangga heran salut iri cemburu kasihan kasian untung untungnya syukur syukurlah alhamdulillah
    insyaallah astaga astaghfirullah mending selain kecuali termasuk bersyukur maaf sorry
    muslim islam kristen katolik hindu buddha konghucu indonesia jawa sunda batak minang betawi
    bugis madura introvert ekstrovert kenalin kenalkan perkenalkan namain anggep anggap doain""".split()
)
_HONORIFICS = frozenset(
    "pak bu ibu bapak prof dr mas mbak mba kak bang om tante ustad ustadz kang teh neng abang mang".split()
)
# First names that are also everyday words. "Aku jatuh cinta" does not mention Cinta.
_EVERYDAY_NAMES = frozenset(
    """cinta sayang kasih indah bunga bintang bulan mentari embun melati mawar permata mutiara intan
    rindu setia suci bening cahaya citra putra putri ratu raja senja fajar angin langit laut awan
    hujan lestari abadi jaya adil jujur sabar tulus ikhlas bagus damai gadis manis cantik agung utama
    iman amanah rahmat berkah hikmah salam harapan mulia pelangi sari ayu budi nada gita panji tiara
    guntur topan anugerah nur dewi dewa mega surya bayu gilang satria kirana tirta""".split()
)

_ME = r"(?:aku|ak|aq|saya|sy|gue|gw|gua)"
_CAPITALISED = rf"(?!(?:{'|'.join(sorted(_FUNCTION_WORDS))})\b)(?-i:[A-Z][\w'\-]+)"
_YOU = r"(?:kamu|kmu|km|kau|lu|lo|elo|anda|cassandra)"
THEM = r"(?:dia|doi|beliau|orangnya|si\s+dia|doski)"
_OF_ME = rf"(?:\s?ku|\s+{_ME})"
ROLE_OF_ME = rf"(?:{RELATION_WORDS}){_OF_ME}"
_PEOPLE = r"(?:orang|org|teman|temen|kawan|sahabat|saudara|anak)"
_OTHERS = (
    rf"(?:(?:semua|seluruh|kebanyakan|banyak|beberapa|sebagian(?:\s+besar)?|para)\s+{_PEOPLE}(?:nya|ku)?|"
    rf"{_PEOPLE}(?:\s*-?\s*{_PEOPLE}|2)?(?:nya|ku)?(?:\s+(?:kampus|kantor|kuliah|kerja|sekolah|sekelas|rumah|dekat|deket|sekitar)(?:nya|ku)?)?"
    r"(?:\s+(?:lain(?:nya)?|dia|banyak|yang\s+lain))?|"
    r"keluarga(?:nya|ku|\s+dia)?|tetangga(?:nya|ku)?|"
    r"(?:ibu|mama|mamah|bunda|ayah|bapak|papa|kakak|adik|adek|abang|nenek|kakek|om|tante|ortu|orang\s*tua|sepupu|dosen|guru)(?:nya|\s+dia)|"
    r"kami|mereka|yang\s+lain(?:nya)?|lainnya|semuanya|semua)"
)
_HABIT = (
    r"(?:biasa(?:nya)?|biasa\s+nya|sering(?:nya)?|suka(?:nya)?|selalu|kadang(?:\s*-\s*kadang|2)?|terkadang|"
    r"dari\s+(?:dulu|awal)|terbiasa|umumnya|akrab|sehari\s*-\s*hari(?:nya)?|seneng(?:nya)?|senang|masih|tetap|tetep|memang|emang)"
)
_ADVERB = (
    rf"(?:{_HABIT}|lebih|paling|juga|jg|sih|mah|tuh|itu|ya|sendiri|doang|aja|saja|udah|sudah|udh|cuma|cuman|"
    r"hanya|justru|malah|sekarang|skrg|yang|yg|pun|pada|kan|jadinya|jadi|di\s+[\w'\-]+)"
)
_ONCE_RE = re.compile(
    r"\b(?:nanti|ntar|tadi|kemarin|kmrn|barusan|besok|lusa|sempat|sempet|pernah|langsung|coba|mau|akan|"
    r"bakal|pengen|pengin|ingin|harus|lagi|lg|sedang|pas|waktu|ketika|saat|sambil|habis|abis|baru|dulu|"
    r"dulunya|boleh|bisa|nyoba|keceplosan|teriak)\b",
    re.IGNORECASE,
)
_HABIT_RE = re.compile(rf"\b{_HABIT}\b", re.IGNORECASE)
_NOT_RE = re.compile(
    r"\b(?:bukan|bukanlah|tidak|tdk|nggak|ngga|enggak|gak|ga|kagak|belum|blm|jangan|jgn|tak|not|don't|never)\b",
    re.IGNORECASE,
)

# ----------------------------------------------------------------------
# What is said as a fact
# ----------------------------------------------------------------------

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]*")
_UNREAL_RE = re.compile(
    r"\b(?:kalau|kalo|klo|jika|seandainya|andai|andaikan|misal|misalnya|umpama|umpamanya|pura-pura|"
    r"seolah|seolah-olah|seakan|seakan-akan|semoga|pengen|pengin|ingin|mau\s+punya|calon|mimpi)\b",
    re.IGNORECASE,
)
_REPORTED_RE = re.compile(
    r"\b(?:katanya|kata\s+\w+|dibilang|dikira|disangka|dianggap|dengar-dengar|denger-denger|gosipnya|kabarnya)\b",
    re.IGNORECASE,
)
_BREAK = (
    r"(?:[,;()]|\s-\s|\b(?:tapi|tetapi|namun|sedangkan|sementara|terus|trus|lalu|kemudian|karena|krn|soalnya|"
    r"padahal|makanya|dan|serta|but|and)\b)"
)
_BREAK_RE = re.compile(_BREAK, re.IGNORECASE)
_ASKS_RE = re.compile(
    r"^\W*(?:(?:eh|oh|btw|nah|terus|trus|jadi|cass|cassandra)\W+)*"
    r"(?:apa(?:kah)?|siapa|kenapa|mengapa|gimana|bagaimana|kapan|di\s*mana|berapa|benarkah|bukankah|"
    r"menurut(?:mu|\s+kamu)|(?:kamu\s+)?(?:masih\s+)?(?:ingat|inget|tahu|tau|kenal|hafal|hapal))\b",
    re.IGNORECASE,
)
_DOUBTING_TAG_RE = re.compile(
    r"^\W*(?:ya|yah|kan|bukan|nggak|gak|ga|benar|bener|betul|iya|right|atau\s+bukan)(?:\s+(?:kan|ya|nggak|gak|ga|bukan|sih))*\W*$",
    re.IGNORECASE,
)


def told_sentences(text: str) -> list[Sentence]:
    """The sentences of ``text`` that tell something.

    From "Pacarku namanya Cinta, enaknya kasih kado apa?" only the question is left out.
    """
    told: list[Sentence] = []
    for match in _SENTENCE_RE.finditer(text or ""):
        sentence = match.group(0)
        if sentence.rstrip().endswith("?"):
            cut = sentence.rfind(",")
            if cut < 0 or _DOUBTING_TAG_RE.match(sentence[cut + 1 :]) or _ASKS_RE.match(sentence):
                continue
            sentence = sentence[:cut]
        if sentence.strip():
            told.append(Sentence(sentence, match.start()))
    return told


def is_told_as_fact(sentence: str, start: int, end: int) -> bool:
    """Whether a part of a sentence is neither a what-if nor somebody else's claim.

    "Aku punya pacar namanya Cinta, kalau capek dia diam" tells a fact before the "kalau".
    """
    if _UNREAL_RE.search(sentence[:start]):
        return False
    before = [m.end() for m in _BREAK_RE.finditer(sentence, 0, start)]
    after = _BREAK_RE.search(sentence, end)
    clause = sentence[before[-1] if before else 0 : after.start() if after else len(sentence)]
    if _REPORTED_RE.search(clause):
        return False
    return _UNREAL_RE.search(sentence, end, after.start() if after else len(sentence)) is None


# ----------------------------------------------------------------------
# One name in a text
# ----------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\W\d_](?:[\w'’\-]*\w)?")
_BEFORE_NAME_RE = re.compile(r"[\s:=\"'`“”‘’*_]*(?:si\s+(?=\S))?[\"'`“”‘’*_]*", re.IGNORECASE)
_QUOTES = "\"'`“”‘’*_"
_GAP_RE = re.compile(r"[ \t]+")
_ENDS_A_NAME_RE = re.compile(
    r"\s*(?:$|[^\w\s]|(?:dia|doi|yang|yg|dan|tapi|namun|orang|org|biasa\w*|aku|saya|gue|itu|adalah|panggilannya|"
    r"karena|soalnya|sih|aja|saja|ya|kok|kalau|kalo|sama|sekarang|hehe|doang|juga)\b)",
    re.IGNORECASE,
)
_RELATION_WORD_RE = re.compile(rf"(?:{RELATION_WORDS})(?:ku|nya|mu)?", re.IGNORECASE)
_WHOSE_RE = re.compile(rf"\b(?:{RELATION_WORDS})(?:nya)?\s+(?:si\s+)?$", re.IGNORECASE)


def _is_name_word(word: str) -> bool:
    key = word.lower()
    if key in _FUNCTION_WORDS or (word.islower() and key in _ORDINARY_WORDS):
        return False
    if key in _HONORIFICS:
        return False
    return _RELATION_WORD_RE.fullmatch(word) is None


def _tidy(words: Sequence[str]) -> str:
    return " ".join(w[:1].upper() + w[1:] if w.islower() else w for w in words)


def read_name(text: str, start: int, *, whole_lower_case: bool = False) -> Optional[tuple[str, int, int]]:
    """The name that begins at ``start``, with where it starts and ends.

    Several words belong together when all of them are capitalised. ``whole_lower_case``
    also accepts "cinta dina puspita", for places where a full name is expected.
    """
    opening = _BEFORE_NAME_RE.match(text, start)
    position = opening.end() if opening else start
    begin = position
    shouting = text.isupper()
    words: list[str] = []
    ends: list[int] = []
    titled = False
    while len(words) < MAX_NAME_WORDS + int(titled):
        match = _WORD_RE.match(text, position)
        if match is None:
            break
        word = match.group(0).lower() if shouting else match.group(0)
        if not words and word.lower() in _HONORIFICS:
            titled = True
        elif not _is_name_word(word):
            break
        elif words and not titled and word[0].isupper() != words[0][0].isupper():
            break
        elif titled and len(words) > 1 and word[0].isupper() != words[1][0].isupper():
            break
        words.append(word)
        ends.append(match.end())
        gap = _GAP_RE.match(text, match.end())
        if gap is None:
            break
        position = gap.end()
    if titled and len(words) < 2:
        return None
    if not words:
        return None
    first = 1 if titled else 0
    if len(words) > first + 1 and words[first].islower():
        if not (whole_lower_case and _ENDS_A_NAME_RE.match(text, ends[-1])):
            words, ends = words[: first + 1], ends[: first + 1]
    name = _tidy(words)
    if len(name) < 2:
        return None
    return name, begin, ends[-1]


def read_name_before(text: str, end: int) -> Optional[tuple[str, int, int]]:
    """The name that ends right before ``end``, as in "Cinta Dina Puspita adalah pacarku"."""
    head = text[:end].rstrip(" \t" + _QUOTES + ",")
    found = [m for m in _WORD_RE.finditer(head)]
    if not found or found[-1].end() != len(head):
        return None
    words: list[re.Match[str]] = []
    for match in reversed(found):
        if words and text[match.end() : words[0].start()].strip(" \t"):
            break
        word = match.group(0)
        if not _is_name_word(word):
            if words and word.lower() in _HONORIFICS:
                words.insert(0, match)
            break
        if words and word[0].isupper() != words[0].group(0)[0].isupper():
            break
        words.insert(0, match)
        if len(words) == MAX_NAME_WORDS:
            break
    if not words or words[0].group(0).lower() in _HONORIFICS and len(words) == 1:
        return None
    if len(words) > 1 and words[0].group(0).lower() in _ORDINARY_WORDS and not text[: words[0].start()].strip():
        words = words[1:]  # "Kangen Cinta, pacarku"
    if len(words) > 1 and words[-1].group(0).islower():
        # Only a clause that starts with the name shows that all these words belong to it
        if text[: words[0].start()].strip() and not re.search(r"[,;]\s*$", text[: words[0].start()]):
            words = words[-1:]
    name = _tidy([w.group(0) for w in words])
    return (name, words[0].start(), words[-1].end()) if len(name) >= 2 else None


_LIKE_A_PERSON_BEFORE = (
    r"(?:si|sama|ama|sm|dengan|dgn|bareng|ketemu|ketemuan|jemput|menjemput|nganter|antar|ajak|ngajak|chat|"
    r"nelpon|nelepon|telepon|telpon|hubungin|hubungi|kangen|rindu|sayang|namanya|bernama|nama|panggil|manggil|"
    r"memanggil|panggilan|kabar|dari|buat|untuk|temenin|nemenin|tanya|nanya|bilang|kasih\s+tahu|halo|hai|"
    r"pacarku|temanku|temenku|sahabatku|adikku|kakakku)"
)
_THE_WORD_ITSELF_BEFORE = (
    r"(?:jatuh|rasa|soal|kisah|cerita|lagu|film|novel|surat|puisi|kata|arti|makna|demi|penuh|tanda|setangkai|"
    r"sebuah|aku|saya|gue|kamu|dia|yang|lebih|sangat|paling|ber)"
)
_LIKE_A_PERSON_AFTER = (
    r"(?:lagi|tadi|kemarin|barusan|semalam|udah|sudah|belum|nggak|gak|ga|bilang|cerita|curhat|ngajak|minta|"
    r"nanya|tanya|marah|ngambek|nangis|sakit|demam|pulang|pergi|datang|dateng|suka|pengen|mau|punya|kuliah|"
    r"kerja|tidur|makan|nelpon|chat|bales|balas|orangnya|anaknya|namanya|sama\s+(?:aku|saya|gue)|dan\s+(?:aku|saya|gue))"
)


def mention_spans(text: str, name: str) -> list[tuple[int, int]]:
    """Where ``text`` names this person, rather than using the same everyday word."""
    wanted = (name or "").strip()
    if len(wanted) < 2:
        return []
    found: list[tuple[int, int]] = []
    for match in re.finditer(rf"(?<!\w){re.escape(wanted)}(?!\w)", text, re.IGNORECASE):
        before, after = text[: match.start()], text[match.end() :]
        if wanted.lower() in _EVERYDAY_NAMES and match.group(0)[0].islower():
            if re.search(rf"\b{_THE_WORD_ITSELF_BEFORE}\s+$", before, re.IGNORECASE):
                continue
            if not (
                re.search(rf"\b{_LIKE_A_PERSON_BEFORE}\s+$", before, re.IGNORECASE)
                or re.match(rf"\s+{_LIKE_A_PERSON_AFTER}\b", after, re.IGNORECASE)
            ):
                continue
        found.append(match.span())
    return found


def mentions(text: str, name: str) -> bool:
    return bool(mention_spans(text, name))


def is_possessor(text: str, position: int) -> bool:
    """Whether the name at ``position`` only says whose relative is meant: "temannya Cinta"."""
    return _WHOSE_RE.search(text[:position]) is not None


def subject_name(clause: str) -> Optional[tuple[str, int, int]]:
    """The name that a clause starts with, after words like "sekarang" and "jadi"."""
    for word in _WORD_RE.finditer(clause):
        if word.group(0).lower() not in _FUNCTION_WORDS:
            return read_name(clause, word.start()) if word.group(0)[0].isupper() else None
    return None


def who_is_named(text: str, people: Sequence[Sequence[str]]) -> list[tuple[int, frozenset[tuple[int, int]]]]:
    """Which of ``people``, each a list of names, a text mentions, and where.

    "Cinta Laura" does not mention Cinta Dina Puspita, though people call her Cinta. The
    first name of a full name is enough when nobody is mentioned in a clearer way.
    """
    words = {w.group(0).lower() for w in _WORD_RE.finditer(text)}
    candidates = [(i, names) for i, names in enumerate(people) if any(n.split()[0].lower() in words for n in names if n)]
    for shortened in (False, True):
        spans: list[tuple[int, tuple[int, int]]] = []
        for index, names in candidates:
            wanted = list(names)
            if shortened:
                wanted = [n.split()[0] for n in names if " " in n and n.split()[0].lower() not in _HONORIFICS]
            for name in wanted:
                for start, end in mention_spans(text, name):
                    if not _goes_on_as_another_name(text, start, end, names):
                        spans.append((index, (start, end)))
        longest = [
            (index, span)
            for index, span in spans
            if not any(o != span and o[0] <= span[0] and span[1] <= o[1] for _, o in spans)
        ]
        if longest:
            order = dict.fromkeys(index for index, _ in longest)
            return [(i, frozenset(s for index, s in longest if index == i)) for i in order]
    return []


def _goes_on_as_another_name(text: str, start: int, end: int, names: Sequence[str]) -> bool:
    after = re.match(r"[ \t]+([A-Z][\w'\-]+)", text[end:])
    if after is None or after.group(1).lower() in _ORDINARY_WORDS or not _is_name_word(after.group(1)):
        return False
    longer = f"{text[start:end]} {after.group(1)}"
    return not any(longer.lower() == n.lower() or is_part_of_name(longer, n) for n in names)


def is_part_of_name(part: str, name: str) -> bool:
    """"Cinta" and "Cinta Dina" are part of "Cinta Dina Puspita", "Laura" is not."""
    short, long = part.lower().split(), name.lower().split()
    return 0 < len(short) < len(long) and any(
        long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1)
    )


# ----------------------------------------------------------------------
# Whom a passage is about
# ----------------------------------------------------------------------

_SELF_RE = re.compile(
    rf"\b(?:namaku|panggilanku|nama(?:\s+(?:lengkap|panjang|asli|panggilan))*(?:ku|\s+{_ME})\b|"
    rf"{_ME}\s+(?:{_ADVERB}\s+)*dipanggil|(?:me)?(?:manggil|panggil)\s+(?:{_ME}|{_YOU})\b|my\s+(?:full\s+)?name)",
    re.IGNORECASE,
)
_THINGS = (
    r"(?:anak\s+)?(?:kucing|anjing|hamster|kelinci|burung|ikan|hewan|peliharaan|kura-kura|motor|mobil|sepeda|"
    r"laptop|komputer|hp|boneka|gitar|tanaman|toko|usaha|aplikasi|proyek|project|band|grup|tim|kafe|cafe|karakter)"
)
_SOMEBODY_ELSES_RE = re.compile(
    rf"\b(?:{_THINGS}(?:ku|nya|\s+{_ME}|\s+dia)?|(?:{RELATION_WORDS})(?:-(?:{RELATION_WORDS}))?nya\s*,?\s*(?:yang\s+)?(?:namanya|bernama|itu)|"
    rf"(?:dia|doi|beliau|mereka|{_YOU}|(?:{RELATION_WORDS})ku|{_CAPITALISED})\s+(?:{_ADVERB}\s+|ada\s+)*punya\s+(?:seorang\s+)?(?:{RELATION_WORDS}))\b",
    re.IGNORECASE,
)


class _Subject(str, Enum):
    SELF = "self"
    OTHER = "other"
    PERSON = "person"


def _last_subject(text: str, end: int, known: str) -> Optional[_Subject]:
    """Whom the text was talking about right before ``end``."""
    found: list[tuple[int, _Subject]] = []
    for pattern, subject in (
        (_SELF_RE, _Subject.SELF),
        (_SOMEBODY_ELSES_RE, _Subject.OTHER),
        (_grammar(known).person, _Subject.PERSON),
    ):
        # The end of a match decides: "pacarku punya kucing" is about the cat by then
        found += [(m.end(), subject) for m in pattern.finditer(text, 0, end)]
    return max(found, key=lambda item: item[0])[1] if found else None


def is_about_something_else(text: str, *, known_names: Sequence[str] = ()) -> bool:
    """Whether ``text`` ends with a pet, a thing, or somebody else's relative as its subject."""
    return _last_subject(text, len(text), alternation_of(known_names)) is _Subject.OTHER


# ----------------------------------------------------------------------
# Who is introduced
# ----------------------------------------------------------------------

# Only next to "punya" or "-ku": "cewekku" is a partner, "cewek" is any girl
_SWEETHEART = r"cewek|cowok|ayang|yayang|bebeb"
_ROLE = (
    r"(?:(?P<friend>teman|temen|kawan|sahabat)(?:\s+(?:baik|dekat|deket|akrab|lama|kecil|cowok|cewek|sekamar|sebangku|"
    r"sekosan|kos|kost|kosan|curhat|main|online|game|gereja|ngaji|rumah|tk|sd|smp|sma|smk|magang|organisasi))+|"
    r"(?P<teacher>dosen|guru)(?:\s+(?:pembimbing|wali|penguji|les|ngaji|favorit|smp|sma|smk))+|"
    rf"(?P<role>{RELATION_WORDS}|{_SWEETHEART})(?:\s+(?:kandung|tiri|angkat|bungsu|sulung|kecil|besar|gede))?)"
)
_WHICH = (
    r"(?:\s+(?:yang|paling|dari|di|waktu|pas|jaman|zaman|sekarang|juga|itu|ini|satu|pertama|kedua|ketiga|terakhir|"
    r"baik|dekat|deket|akrab|lama|baru|kecil|besar|gede|tua|muda|bungsu|sulung|kandung|tiri|cowok|cewek|laki-laki|"
    r"perempuan|kampus|kantor|kuliah|sekolah|rumah|tk|sd|smp|sma|smk))*"
)
_OF_MINE = rf"{_ROLE}-?{_OF_ME}\b"
_IS = r"(?:itu\s+adalah|adalah|merupakan|ialah|itu|yaitu)"
_ROLE_FIRST_RE = re.compile(
    rf"\b(?P<nama>nama\s+)?{_OF_MINE}"
    rf"(?:{_WHICH}\s*,?\s*(?P<called>(?:yang\s+)?(?:namanya|bernama)(?:\s+(?:adalah|itu))?)|\s+(?P<is>{_IS})|(?P<comma>\s*,))?(?:\s+si\b)?",
    re.IGNORECASE,
)
_HAVE_RE = re.compile(rf"\bpunya\s+(?:seorang\s+|satu\s+)?{_ROLE}\b", re.IGNORECASE)
_HAVE_CALLED_RE = re.compile(
    rf"{_WHICH}\s*,?\s*(?:yang\s+)?(?:namanya|bernama)(?:\s+(?:adalah|itu|si))?\b", re.IGNORECASE
)
_CALLED_RE = re.compile(
    rf"\b(?:namanya|(?:{THEM}\s+)?bernama|nama\s+{THEM})\b(?:\s+(?:adalah|itu|si)\b)?", re.IGNORECASE
)
_THEN_ROLE_RE = re.compile(
    rf"\s*(?:,\s*|\bdan\s+)?(?:(?:{THEM}|ia|yang)\s+)?(?:(?:{_IS}|emang|memang)\s+)*{_OF_MINE}", re.IGNORECASE
)
_MY_ROLE_RE = re.compile(rf"\b{_OF_MINE}", re.IGNORECASE)
_BEFORE_ROLE_RE = re.compile(
    rf"\s+(?P<is>(?:{_IS}|tuh)(?:\s+(?:memang|emang|sekarang|juga|masih))*\s+)$"
    r"|(?P<comma>\s*,\s*)$|\s+yang\s+(?:sekarang|kini)\s+(?:jadi\s+)?$"
    r"|\s+(?:(?:memang|emang|juga|masih|(?:sekarang\s+)?(?:udah|sudah|akhirnya|resmi)(?:\s+resmi)?\s+jadi)\s+)*$",
    re.IGNORECASE,
)
_APPOSITION_ENDS_RE = re.compile(r"\s*(?:$|[,.!;)]|(?:yang|dari|di|waktu|pas|sejak)\b)", re.IGNORECASE)
_DENIED_RE = re.compile(rf"(?:{_NOT_RE.pattern})\s+(?:(?:si|lagi|jadi)\s+)?$", re.IGNORECASE)
_FORMERLY_RE = re.compile(r"\b(?:dulu|dulunya|awalnya|tadinya|sebelumnya|mulanya)\b", re.IGNORECASE)
_BY_NOW = (
    r"(?:(?:lagi|sedang|sekarang|udah|udh|sudah|baru|barusan|saja|aja|akhirnya|resmi|masih|mulai|kemarin|tadi)\s+)*"
)
_TOGETHER = r"(?P<verb>pacaran|jadian|balikan|tunangan|menikah|nikah|putus|cerai)"
_TOGETHER_WITH_RE = re.compile(
    rf"\b(?:{_ME}|kami|kita)\s+{_BY_NOW}{_TOGETHER}\s+(?:lagi\s+)?(?:sama|ama|sm|dari|dengan|dgn)\b(?:\s+si\b)?",
    re.IGNORECASE,
)
_ME_AND_RE = re.compile(rf"\b{_ME}\s+(?:sama|ama|dan|dengan|dgn)\b(?:\s+si\b)?", re.IGNORECASE)
_ARE_TOGETHER_RE = re.compile(rf"\s+{_BY_NOW}{_TOGETHER}\b", re.IGNORECASE)
_FROM_ENGLISH = {
    "partner": "partner", "girlfriend": "partner", "boyfriend": "partner", "wife": "partner", "husband": "partner",
    "best friend": "best_friend", "friend": "friend", "classmate": "classmate", "colleague": "colleague",
    "coworker": "colleague", "brother": "sibling", "sister": "sibling", "mother": "mother", "mom": "mother",
    "father": "father", "dad": "father", "mentor": "mentor", "lecturer": "lecturer", "teacher": "lecturer",
}
_MY_ENGLISH_RE = re.compile(
    rf"\bmy\s+(?P<role>{'|'.join(_FROM_ENGLISH).replace(' ', chr(92) + 's+')})(?:'s\s+name)?\s+is\b", re.IGNORECASE
)


def _relationship_in(match: re.Match[str]) -> str:
    """The relationship that a match of ``_ROLE`` stands for."""
    words = match.group("friend") or match.group("teacher") or match.group("role")
    if re.fullmatch(_SWEETHEART, words, re.IGNORECASE):
        return "partner"
    return relation_type(words) or "other"


def _is_proper(sentence: str, name: tuple[str, int, int]) -> bool:
    """Whether capital letters alone show a name: "pacarku Cinta", but not "adikku SMA"."""
    words = [w.group(0) for w in _WORD_RE.finditer(sentence, name[1], name[2])]
    if not words or not words[0][0].isupper():
        return False
    return len(words) > 1 or not (words[0].lower() in _ORDINARY_WORDS or (words[0].isupper() and not sentence.isupper()))


def read_introductions(text: str) -> list[Introduction]:
    """Everybody whom ``text`` names together with their relationship to the speaker."""
    found: list[Introduction] = []
    for sentence in told_sentences(text):
        taken: set[int] = set()
        # "Cinta itu pacarku, Budi itu temanku": the closest words belong together
        for _, start, end, name, role, kind, is_news in sorted(_introductions_in(sentence.text)):
            if taken & {name[1], role} or _DENIED_RE.search(sentence.text[:start]):
                continue
            if is_told_as_fact(sentence.text, start, end):
                taken |= {name[1], role}
                found.append(Introduction(name[0], kind, sentence.start + start, sentence.start + end, is_news))
    return sorted(found, key=lambda i: i.start)


_Candidate = tuple[int, int, int, tuple[str, int, int], int, str, bool]


def _introductions_in(words: str) -> list[_Candidate]:
    """``(looseness, start, end, name, where the role stands, relationship, is news)``."""
    found: list[_Candidate] = []
    for match in _MY_ENGLISH_RE.finditer(words):
        if name := read_name(words, match.end()):
            role = re.sub(r"\s+", " ", match.group("role").lower())
            found.append((0, match.start(), name[2], name, match.start(), _FROM_ENGLISH[role], False))
    for match in _HAVE_RE.finditer(words):
        called = _HAVE_CALLED_RE.match(words, match.end())
        name = read_name(words, called.end(), whole_lower_case=True) if called else None
        if name and not _is_somebody_elses(words, match.start()):
            found.append((0, match.start(), name[2], name, match.start(), _relationship_in(match), False))
    for match in _ROLE_FIRST_RE.finditer(words):
        called = bool(match.group("called") or match.group("nama"))
        name = read_name(words, match.end(), whole_lower_case=called)
        if name is None:
            continue
        looseness, proper = 0, _is_proper(words, name)
        if match.group("is") and not called:
            # "pacarku adalah cinta", but not "pacarku itu pelupa"
            if not proper and (match.group("is").lower() == "itu" or not _ENDS_A_NAME_RE.match(words, name[2])):
                continue
        elif not called:
            looseness = 3 if match.group("comma") else 1
            if not proper or (looseness == 3 and not _APPOSITION_ENDS_RE.match(words, name[2])):
                continue
        found.append((looseness, match.start(), name[2], name, match.start(), _relationship_in(match), False))
    for match in _CALLED_RE.finditer(words):
        name = read_name(words, match.end(), whole_lower_case=True)
        role = _THEN_ROLE_RE.match(words, name[2]) if name else None
        if name and role:
            at = role.end() - len(role.group(0).split()[-1])
            found.append((0, match.start(), role.end(), name, at, _relationship_in(role), False))
    for match in _MY_ROLE_RE.finditer(words):
        link = _BEFORE_ROLE_RE.search(words[: match.start()])
        name = read_name_before(words, link.start()) if link else None
        if link is None or name is None or _FORMERLY_RE.search(_clause(words, name[1])[1] + words[name[2] : match.start()]):
            continue
        proper, before = _is_proper(words, name), words[: name[1]].split()
        alone = not before or before[-1][-1] in ",;:" or (before[-1].lower() in _FUNCTION_WORDS and before[-1].lower() not in ("yang", "yg"))
        is_one_word = " " not in words[name[1] : name[2]]
        # A capital letter that starts the sentence shows less than one in the middle of it
        looseness = 0 if link.group("is") else 3 if link.group("comma") else 2 if is_one_word and not before else 1
        if not proper and (looseness in (1, 2) or not alone or (looseness == 3 and before)):
            continue
        if looseness == 3 and not _APPOSITION_ENDS_RE.match(words, match.end()):
            continue
        found.append((looseness, name[1], match.end(), name, match.start(), _relationship_in(match), False))
    for match in _TOGETHER_WITH_RE.finditer(words):
        if name := read_name(words, match.end()):
            found.append((0, match.start(), name[2], name, match.start("verb"), _since(match), True))
    for match in _ME_AND_RE.finditer(words):
        name = read_name(words, match.end())
        together = _ARE_TOGETHER_RE.match(words, name[2]) if name else None
        if name and together:
            found.append((0, match.start(), together.end(), name, together.start("verb"), _since(together), True))
    return found


def _since(match: re.Match[str]) -> str:
    return "ex_partner" if match.group("verb").lower() in ("putus", "cerai") else "partner"


def _is_somebody_elses(sentence: str, position: int) -> bool:
    """"Cinta punya adik namanya Rara": the sister belongs to Cinta."""
    return any(m.start() < position < m.end() for m in _SOMEBODY_ELSES_RE.finditer(sentence))


_SEVERAL_RE = re.compile(r"(?:\w-|\b(?:para|semua|beberapa|banyak|salah\s+satu|antar)\s+)$", re.IGNORECASE)
_NAMED_THING_RE = re.compile(
    rf"\b(?:{_THINGS}|buku|novel|komik|film|lagu|drama|serial|anime|game|permainan|restoran|resto|warung|hotel|"
    r"perusahaan|kantor|kampus|sekolah|universitas|kota|desa|tempat|acara|komunitas|organisasi|produk|merek|brand|"
    r"hadiah|kado|baju|sepatu|parfum|obat|makanan|minuman|kue|penyakit|dokter|grup)(?:ku|nya)?\b",
    re.IGNORECASE,
)


def read_role_mentions(text: str) -> list[RoleMention]:
    """Where ``text`` speaks of "pacarku" or says "aku punya pacar"."""
    found = [
        RoleMention(_relationship_in(m), m.start(), m.end())
        for m in _MY_ROLE_RE.finditer(text)
        if not _SEVERAL_RE.search(text[: m.start()])  # "temen-temenku" are nobody in particular
    ]
    for match in _HAVE_RE.finditer(text):
        if not _is_somebody_elses(text, match.start()) and not _NOT_RE.search(_clause(text, match.start())[1]):
            found.append(RoleMention(_relationship_in(match), match.start(), match.end(), is_new=True))
    return sorted(found, key=lambda r: r.start)


def read_bare_names(text: str, *, known_names: Sequence[str] = ()) -> list[NameStatement]:
    """"Namanya Cinta Dina Puspita." after somebody was mentioned without a name."""
    found: list[NameStatement] = []
    for sentence in told_sentences(text):
        for match in _CALLED_RE.finditer(sentence.text):
            name = read_name(sentence.text, match.end(), whole_lower_case=True)
            before = _WORD_RE.findall(_clause(sentence.text, match.start())[1])
            if name is None or any(w.lower() not in _FUNCTION_WORDS or _NOT_RE.fullmatch(w) for w in before):
                continue  # "lagi baca buku namanya ..."
            start, end = sentence.start + match.start(), sentence.start + name[2]
            if _last_subject(text, start, alternation_of(known_names)) is _Subject.OTHER:
                continue
            if is_told_as_fact(sentence.text, match.start(), name[2]):
                found.append(NameStatement(NameKind.INTRODUCED, name[0], start, end))
    return found


def may_be_named_next(between: str, *, is_new: bool) -> bool:
    """Whether "namanya ..." after ``between`` still is about the person mentioned before it."""
    return _NAMED_THING_RE.search(between) is None and len(between.split()) <= (8 if is_new else 3)


# ----------------------------------------------------------------------
# Grammar of naming
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Grammar:
    caller: re.Pattern[str]
    call_object: re.Pattern[str]
    modifiers: tuple[tuple[str, re.Pattern[str]], ...]
    full_name_of: re.Pattern[str]
    giver: re.Pattern[str]
    somebody: re.Pattern[str]
    person: re.Pattern[str]


_CALL_RE = re.compile(
    r"\b(?P<form>ku\s?|di\s?)?(?P<verb>(?:me)?(?:manggil|panggil)|menyebut|nyebut|sebut|menyapa|nyapa|sapa|kenal)"
    r"(?P<nya>\s?nya)?(?P<suffix>in|kan)?\b",
    re.IGNORECASE,
)
_CALL_LINK_RE = re.compile(
    r"\s*(?:(?P<by_name>(?:dengan|dgn|pakai|pake|memakai|pke)\s+(?:(?:nama|panggilan|sebutan|julukan)(?:\s+(?:kesayangan|sayang|khusus|akrab|spesial))?\s*)?|"
    r"sebagai\s+)|(?:itu|tuh|sih|juga|jg|jadi|ya|aja|cukup|yaitu|yakni|adalah|biasanya|seringnya|lebih\s+sering)\s+|[:=]\s*)*",
    re.IGNORECASE,
)
_NAME_NOUN_RE = re.compile(
    r"\b(?:nama\s+)?(?P<noun>panggilan|sebutan|julukan|nickname)(?P<suffix>ku|nya|mu)?\b"
    r"|\bnama\s+(?P<pet>kesayangan|sayang|kecil|akrab|panggilan)(?P<pet_suffix>ku|nya|mu)?\b",
    re.IGNORECASE,
)
_FULL_NAME_RE = re.compile(
    r"\bnama(?:\s+(?:lengkap|panjang|asli|sebenarnya|sebenernya|resmi|ktp))+(?P<suffix>ku|nya|mu)?\b(?:\s+(?:lengkap|panjang|asli)nya)?"
    r"|\bnama\s+(?:lengkap|panjang|asli)nya\b|\b(?P<bare>lengkapnya|panjangnya|aslinya)\b",
    re.IGNORECASE,
)
_LINK_RE = re.compile(
    r"\s*(?:(?:yaitu|yakni|itu|adalah|ialah|namanya|tuh|sih|is)\b\s*|[:=,]\s*|[-–]\s+)*", re.IGNORECASE
)
_STRONG_LINK_RE = re.compile(r"\s*(?:itu|adalah|merupakan|ialah|tuh|is|yaitu|itu\s+adalah)\s*$", re.IGNORECASE)
_GIVEN_BY_ME_AFTER_RE = re.compile(rf"\s*,?\s*(?:sama|oleh|ama|sm|dari)\s*(?:{_ME}|ku)\b|\s+olehku\b", re.IGNORECASE)
_GIVEN_BY_OTHERS_AFTER_RE = re.compile(rf"\s*,?\s*(?:sama|oleh|ama|sm)\s+{_OTHERS}\b", re.IGNORECASE)
# "kalau orang-orang manggilnya Cinta, kalau aku manggilnya Cici" sets a contrast, no condition
_AS_FOR_RE = re.compile(
    rf"\b(?:kalau|kalo|klo)(?=\s+(?:{_ADVERB}\s+)*(?:(?:{_ME}|{_OTHERS}|{THEM}|di\s+\w+)\s+(?:{_ADVERB}\s+)*)*"
    r"(?:(?:ku|di)?(?:me)?(?:manggil|panggil)|punya\b))",
    re.IGNORECASE,
)
_HER_REACTION_RE = re.compile(
    rf"\s*,\s*(?:{THEM}|pasti|nanti|bakal|langsung|malah|apa|gimana|boleh|{_YOU})\b", re.IGNORECASE
)
_ENGLISH = (
    (NameKind.COMMON, re.compile(
        r"\b(?:people|everyone|everybody|they|others|most\s+people|(?:her|his|their|our)\s+(?:friends|family))\s+"
        r"(?:(?:usually|often|always|all|just|mostly)\s+)*calls?\s+(?:her|him|them)\b", re.IGNORECASE)),
    (NameKind.COMMON, re.compile(
        r"\b(?:she|he)\s+(?:usually\s+)?(?:goes\s+by|is\s+(?:usually\s+|often\s+)?called)\b"
        r"|\b(?:her|his)\s+nickname\s+is\b", re.IGNORECASE)),
    (NameKind.NICKNAME, re.compile(
        r"\bi\s+(?:(?:usually|often|always|just)\s+)*call\s+(?:her|him|them)\b"
        r"|\bmy\s+(?:(?:pet|special)\s+)?(?:nick)?name\s+for\s+(?:her|him|them)\s+is\b", re.IGNORECASE)),
    (NameKind.FULL, re.compile(r"\b(?:her|his)\s+full\s+name\s+is\b", re.IGNORECASE)),
)

_INTIMATE = (
    r"(?:kesayangan|sayang|khusus|spesial|special|istimewa|mesra|manja|romantis|pribadi|rahasia|unik|lucu|"
    r"imut|gemes|sendiri|tersendiri|favorit)"
)
_NEUTRAL = r"(?:akrab|umum|sehari\s*-\s*hari|biasa|resmi|kecil|populer|waktu\s+kecil|di\s+(?:rumah|kampus|kantor|sekolah|keluarga\w*|kelas))"


def alternation_of(names: Iterable[str]) -> str:
    """``names`` as part of a pattern, longest first. Matches nothing when there are none."""
    return "|".join(re.escape(n) for n in sorted(set(names), key=len, reverse=True) if n.strip()) or r"(?!)"


@lru_cache(maxsize=64)
def _grammar(known: str) -> _Grammar:
    """Patterns that also recognise the names in ``known``, an alternation of people's names."""
    named = rf"(?:si\s+)?(?:{known})"
    somebody = rf"(?:(?P<role>{ROLE_OF_ME})|(?P<name>{named}))"
    flags = re.IGNORECASE
    return _Grammar(
        caller=re.compile(
            rf"(?:(?<!\w)(?:(?P<role>{ROLE_OF_ME})|(?P<name>{named})|(?P<them>{THEM})|(?P<capital>(?!{_OTHERS}\b){_CAPITALISED}(?:\s+{_CAPITALISED})*))"
            rf"\s+(?:{_ADVERB}\s+)*)?"
            rf"(?:(?<!\w)(?:(?P<me>{_ME})|(?P<others>{_OTHERS}))\s+)?(?:(?<!\w){_ADVERB}\s+)*$",
            flags,
        ),
        call_object=re.compile(rf"\s+(?:(?P<them>{THEM})|(?P<self>{_ME}|{_YOU})|{somebody})\b", flags),
        modifiers=(
            ("others", re.compile(rf"\s+(?:dari|dr)\s+(?:{_OTHERS})\b", flags)),
            ("me", re.compile(rf"\s+(?:dari|dr)\s*(?:ku|{_ME})\b", flags)),
            ("for_me", re.compile(rf"\s+(?:untuk|buat|bwt|utk|ke|bagi|kepada)\s*(?:ku|{_ME})\b", flags)),
            ("for", re.compile(
                rf"\s+(?:untuk|buat|bwt|utk|ke|bagi|kepada|pada|dari)\s*(?:nya|{THEM}|{somebody})\b", flags)),
            ("me", re.compile(rf"\s+{_INTIMATE}(?:ku|\s+{_ME})\b", flags)),
            ("intimate", re.compile(rf"\s+{_INTIMATE}(?:nya)?\b", flags)),
            ("neutral", re.compile(rf"\s+{_NEUTRAL}(?:nya)?\b", flags)),
            ("me", re.compile(rf"\s+yang\s+(?:[\w'\-]+\s+){{0,3}}?(?:{_ME}|ku\w+)(?:\s+(?!yaitu|yakni|itu|adalah)[\w'\-]+){{0,4}}(?=\s*(?:,|:|yaitu|yakni|itu|adalah|$))", flags)),
            ("possessor_me", re.compile(rf"\s+{_ME}\b", flags)),
            ("them", re.compile(rf"\s+{THEM}\b", flags)),
            ("of", re.compile(rf"\s+{somebody}\b", flags)),
            ("filler", re.compile(r"\s+(?:juga|sih|tuh|nih|gitu|tertentu|memang|emang|baru|lain)\b", flags)),
        ),
        full_name_of=re.compile(
            rf"\s+(?:(?P<them>{THEM})|(?P<self>{_ME})|{somebody}(?=\s+(?:itu|adalah|yaitu|:))"
            rf"|(?P<capital>(?!{_OTHERS}\b){_CAPITALISED})(?=\s+(?:itu|adalah|yaitu|:)))\b",
            flags,
        ),
        giver=re.compile(
            rf"(?:(?<!\w)(?:(?P<me>{_ME})|(?P<others>{_OTHERS})|(?P<them>{THEM}|{named}))\s+)?(?:(?<!\w){_ADVERB}\s+|ada\s+)*"
            r"(?:punya(?:in)?|kasih(?:in)?|ngasih(?:in)?|kasi|ngasi|beri|memberi|memberikan|buat(?:in)?|bikin(?:in)?|pakai|pake|ada)"
            rf"(?:\s+(?:(?P<to_them>{THEM}|nya)|(?P<to_me>{_ME})|{somebody}))?(?:\s+(?:satu|dua|tiga|beberapa|banyak|sebuah|suatu))?\s*$",
            flags,
        ),
        somebody=re.compile(rf"(?<!\w){somebody}(?!\w)", flags),
        person=re.compile(
            rf"(?<!\w)(?:{ROLE_OF_ME}|{named}|punya\s+(?:seorang\s+)?(?:{RELATION_WORDS}))(?!\w)", flags
        ),
    )


def _clause(sentence: str, position: int) -> tuple[int, str]:
    """The text between the last break and ``position``, and where it starts."""
    breaks = [m.end() for m in _BREAK_RE.finditer(sentence, 0, position)]
    start = breaks[-1] if breaks else 0
    return start, sentence[start:position]


def person_in(name: Optional[str], role: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """``(name, relation)`` of the words a pattern caught, such as "si Cinta" or "pacarku"."""
    if role:
        return None, relation_type(re.sub(rf"{_OF_ME}$", "", role.strip(), flags=re.IGNORECASE))
    return (re.sub(r"^si\s+", "", name, flags=re.IGNORECASE) if name else None), None


def _whom(match: Optional[re.Match[str]]) -> tuple[Optional[str], Optional[str]]:
    groups = match.groupdict() if match else {}
    return person_in(groups.get("name"), groups.get("role"))


def _subject_of(caller: re.Match[str]) -> tuple[Optional[str], Optional[str]]:
    """Like ``_whom``, also for somebody who was never introduced: "Budi biasa dipanggil Bud"."""
    capital = " ".join(w for w in (caller.group("capital") or "").split() if _is_name_word(w))
    return (capital, None) if capital else _whom(caller)


def read_name_statements(
    text: str, *, known_names: Sequence[str] = (), own_names: Sequence[str] = ()
) -> list[NameStatement]:
    """Every name that ``text`` gives to somebody other than the speaker, in order.

    ``known_names`` are names of people the speaker has told about, which makes
    "aku manggil Cinta Cici" readable. ``own_names`` belong to the speaker.
    """
    if not re.search(r"pan(?:ggil)|manggil|sebut|sapa|kenal|julukan|nickname|nama|call|goes\s+by|lengkapnya|aslinya", text, re.IGNORECASE):
        return []
    known = alternation_of(known_names)
    own = {n.strip().lower() for n in own_names}
    found: list[NameStatement] = []
    for sentence in told_sentences(text):
        here: list[NameStatement] = []
        for read in (_read_calls, _read_name_nouns, _read_full_names, _read_english):
            here += read(sentence.text, known)
        here += [more for statement in here for more in _listed_with(sentence.text, statement)]
        here.sort(key=lambda s: (s.start, s.also, s.end))
        for statement in here:
            begins, ends = sentence.start + statement.start, sentence.start + statement.end
            if statement.name.lower() in own:
                continue
            if statement.about and statement.about.lower() in own:
                continue
            if any(s.start < ends and begins < s.end and s.name == statement.name for s in found):
                continue
            if statement.about is None and statement.about_relation is None:
                subject = _last_subject(text, begins, known)
                if subject is _Subject.OTHER or (
                    subject is _Subject.SELF and not _says_them(sentence.text, statement)
                ):
                    continue
            elif statement.about and any(
                is_part_of_name(f"{statement.about} {statement.name}", full)
                or f"{statement.about} {statement.name}".lower() == full.lower()
                for full in known_names
            ):
                continue  # "manggil Cinta Dina" is one name when she is Cinta Dina Puspita
            also = statement.also or _ALSO_RE.search(sentence.text, statement.start, _clause_end(sentence.text, statement.end)) is not None
            found.append(replace(statement, start=begins, end=ends, also=also))
    return found


_ALSO_RE = re.compile(r"\b(?:kadang(?:\s*-\s*kadang|2)?|terkadang|sesekali|juga|jg|sometimes|also)\b", re.IGNORECASE)
_LIST_GAP_RE = re.compile(
    r"\s*(?:(?P<or>,?\s*(?:atau|dan|&|or|and)\s+(?:(?:kadang|juga)\s+)?|\s*/\s*|,\s*(?:kadang(?:\s*-\s*kadang)?|terkadang)\s+)|,\s*)",
    re.IGNORECASE,
)
_LIST_ENDS_RE = re.compile(r"\s*(?:$|[.,!?;)/]|(?:atau|dan|sama|oleh|ama|sih|juga)\b)", re.IGNORECASE)


def _clause_end(sentence: str, position: int) -> int:
    after = _BREAK_RE.search(sentence, position)
    return after.start() if after else len(sentence)


def _listed_with(sentence: str, statement: NameStatement) -> list[NameStatement]:
    """The other names of "biasa dipanggil Cinta, Dina, atau Puspi"."""
    if sentence[statement.start : statement.end].rstrip(_QUOTES).lower().endswith(statement.name.lower()) is False:
        return []
    names: list[NameStatement] = []
    waiting: list[NameStatement] = []  # after a comma only; "atau" has to follow
    position = statement.end
    while True:
        gap = _LIST_GAP_RE.match(sentence, position)
        read = read_name(sentence, gap.end()) if gap is not None else None
        if read is None or not _LIST_ENDS_RE.match(sentence, read[2]):
            return names
        waiting.append(replace(statement, name=read[0], end=read[2], also=True))
        if gap.group("or"):
            names, waiting = names + waiting, []
        position = read[2]


_THEM_RE = re.compile(rf"\b(?:{THEM}|\w+nya)\b", re.IGNORECASE)


def _says_them(sentence: str, statement: NameStatement) -> bool:
    return _THEM_RE.search(sentence, statement.start, statement.end) is not None


def _follows_a_person(sentence: str, position: int, known: str) -> bool:
    """Whether the sentence already introduced somebody: "namanya Cinta, aku panggil Cici"."""
    before = sentence[:position]
    return (
        re.search(r"\b(?:namanya|bernama|nama\s+(?:lengkap|panjang|asli)\w*|panggilannya)\b", before, re.IGNORECASE) is not None
        or _grammar(known).person.search(before) is not None
        or re.search(rf"(?:manggil|panggil|nyebut)(?:nya|\s+{THEM})\b", before, re.IGNORECASE) is not None
    )


def _read_calls(sentence: str, known: str) -> list[NameStatement]:
    """"orang-orang biasa manggil dia X", "aku manggilnya X", "kupanggil X", "biasa dipanggil X"."""
    grammar = _grammar(known)
    found: list[NameStatement] = []
    for call in _CALL_RE.finditer(sentence):
        form = (call.group("form") or "").strip().lower()
        verb = call.group("verb").lower()
        clause_start, left = _clause(sentence, call.start())
        caller = grammar.caller.search(left)
        if caller is None or _NOT_RE.search(left):
            continue
        who = caller.groupdict()
        topic = bool(who["role"] or who["name"] or who["them"])
        habitual = _HABIT_RE.search(left) is not None
        if _ONCE_RE.search(left) and not habitual:
            continue

        # What stands before the part that was understood: "temenku yang cewek | biasa dipanggil"
        lead = left[: caller.start()]
        lead_words = _WORD_RE.findall(lead)
        unknown_subject = bool(lead_words) and lead_words[-1].lower() not in _FUNCTION_WORDS

        read = _read_called_name(sentence, call.end(), grammar, passive=form == "di")
        if read is None:
            continue
        target, agent, named, name, name_end, spoken_to_self = read
        if spoken_to_self:
            continue
        has_object = bool(call.group("nya")) or target is not None
        after_me = _GIVEN_BY_ME_AFTER_RE.match(sentence, name_end)
        if verb == "kenal" and not named:
            continue
        if form == "di":
            if who["me"] or who["others"]:
                continue  # "aku biasa dipanggil Aris", "temannya biasa dipanggil Bud"
            about, relation = _subject_of(caller)
            if who["capital"] and about is None:
                continue  # "Temannya biasa dipanggil Bud"
            if unknown_subject and not topic and not who["capital"]:
                people = list(grammar.somebody.finditer(lead))
                if not people:
                    continue
                about, relation = _whom(people[-1])
            by_me = agent == "me" or after_me is not None
            by_others = agent == "others" or _GIVEN_BY_OTHERS_AFTER_RE.match(sentence, name_end) is not None
            settled = habitual or named or by_me or by_others
            if not settled:
                # "dia dipanggil Budi" may also mean that Budi called her
                if not (found or topic or _follows_a_person(sentence, call.start(), known)):
                    continue
                if name.split()[0].lower() in _HONORIFICS or not _ENDS_A_NAME_RE.match(sentence, name_end):
                    continue
            kind = NameKind.NICKNAME if by_me else NameKind.COMMON
        elif form == "ku" or who["me"]:
            if verb in ("sebut", "kenal") and not form:
                continue  # "aku sebut aja Budi" hides a name
            if not (has_object or named or topic or _follows_a_person(sentence, call.start(), known)):
                # "aku biasa panggil Cici" names her, "aku biasa panggil Pak Hadi buat ..." asks him over
                if not habitual or not _ENDS_A_NAME_RE.match(sentence, name_end):
                    continue
            if not has_object and not named and not topic and " " in name and name.split()[0].lower() not in _HONORIFICS:
                continue  # "aku biasa panggil Budi Bud": one name or two?
            kind = NameKind.NICKNAME
            about, relation = _whom(target) if target is not None else _subject_of(caller)
        elif who["others"] or who["role"] or who["name"] or who["capital"]:
            if who["capital"] and not who["others"] and not _is_name_word(who["capital"].split()[-1]):
                continue
            if not has_object and not (who["others"] and habitual):
                continue
            kind = NameKind.COMMON
            about, relation = _whom(target)
        elif who["them"]:
            continue  # "dia manggil Budi ..."
        else:
            if not has_object or verb in ("sebut", "kenal"):
                continue
            # "biasa manggil dia Cici" and the request "panggil dia Cici" come from the speaker
            kind = NameKind.COMMON if unknown_subject else NameKind.NICKNAME
            about, relation = _whom(target)

        begins = clause_start + (caller.start() if caller.group(0) else len(left))
        if not _is_told(sentence, begins, name_end):
            continue
        found.append(NameStatement(kind, name, begins, name_end, about, relation))
    return found


def _is_told(sentence: str, start: int, end: int) -> bool:
    """Like ``is_told_as_fact``, for sentences in which "kalau" may only set a contrast."""
    as_for = [m for m in _AS_FOR_RE.finditer(sentence) if m.start() < end]
    if as_for and _HER_REACTION_RE.match(sentence, end):
        return False  # "kalau aku manggil dia Cici, dia marah"
    for match in as_for:
        sentence = sentence[: match.start()] + " " * len(match.group(0)) + sentence[match.end() :]
    return is_told_as_fact(sentence, start, end)


def _read_called_name(sentence: str, position: int, grammar: _Grammar, *, passive: bool):
    """``(whom, agent, with a naming phrase, name, end, calls the speaker)`` after a calling verb."""
    agent: Optional[str] = None
    if passive:
        by = re.compile(
            rf"\s+(?:(?:sama|oleh|ama|sm|dari)\s+)?(?:(?P<me>{_ME})|(?P<others>{_OTHERS}))\b", re.IGNORECASE
        ).match(sentence, position)
        if by is not None:
            agent = "me" if by.group("me") else "others"
            position = by.end()
    for target in (grammar.call_object.match(sentence, position), None):
        if target is not None and target.group("self"):
            return (None, agent, False, "", position, True)
        after = target.end() if target is not None else position
        link = _CALL_LINK_RE.match(sentence, after)
        begin = link.end() if link is not None else after
        if begin == after and begin < len(sentence) and not sentence[begin].isspace():
            continue
        read = read_name(sentence, begin)
        if read is not None and not _NOT_RE.search(sentence[after:begin]):
            return (target, agent, bool(link and link.group("by_name")), read[0], read[2], False)
        if target is None:
            return None
    return None


def _read_name_nouns(sentence: str, known: str) -> list[NameStatement]:
    """"aku punya panggilan khusus buat dia, X", "panggilannya X", "X itu panggilan dariku"."""
    grammar = _grammar(known)
    found: list[NameStatement] = []
    for noun in _NAME_NOUN_RE.finditer(sentence):
        clause_start, left = _clause(sentence, noun.start())
        if _NOT_RE.search(left):
            continue
        suffix = (noun.group("suffix") or noun.group("pet_suffix") or "").lower()
        if suffix == "mu":
            continue
        giver = grammar.giver.search(left)
        if giver is not None and giver.group("to_me"):
            continue
        reading = _read_noun_phrase(sentence, noun, left, clause_start, grammar, possessor=suffix == "nya")
        if reading is None:
            continue
        tags, whom, position, (name, name_start, name_end), reverse = reading
        whom = whom if any(whom) else _whom(giver)

        by_me = "me" in tags or bool(giver and giver.group("me"))
        by_others = "others" in tags or bool(giver and (giver.group("others") or giver.group("them")))
        about_somebody = bool(tags & {"for", "of", "them"}) or any(whom) or suffix == "nya" or bool(
            giver and giver.group("to_them")
        )
        if suffix == "ku" or "possessor_me" in tags:
            # "panggilanku Aris" is the speaker's own, "panggilanku buat dia Cici" is not
            if not about_somebody:
                continue
            by_me = True
        dative = re.compile(
            rf"\s+(?:untuk|buat|bwt|utk|ke|bagi|kepada)\s*(?:(?P<them>nya|{THEM})|(?P<role>{ROLE_OF_ME})|(?P<name>(?:si\s+)?(?:{known}))|(?P<me>ku|{_ME}))\b",
            re.IGNORECASE,
        ).match(sentence, name_end)
        if dative is not None and not reverse:
            if dative.group("me"):
                continue
            about_somebody = True
            whom = _whom(dative) if any(_whom(dative)) else whom
            name_end = dative.end()
        if by_me or ("intimate" in tags and not by_others):
            kind = NameKind.NICKNAME
        else:
            kind = NameKind.COMMON
        if not (by_me or by_others or about_somebody or _follows_a_person(sentence, noun.start(), known)):
            continue
        start = min(name_start, clause_start + (giver.start() if giver else len(left)))
        end = max(name_end, position)
        if _is_told(sentence, start, end) and not (
            giver is not None and _ONCE_RE.search(giver.group(0)) and not _HABIT_RE.search(left)
        ):
            found.append(NameStatement(kind, name, start, end, *whom))
    return found


def _read_noun_phrase(
    sentence: str, noun: re.Match[str], left: str, clause_start: int, grammar: _Grammar, *, possessor: bool
):
    """``(tags, whom, end of the phrase, name, the name stood first)``, or None without a name."""
    for of_allowed in (True, False):
        tags: set[str] = {"them"} if possessor else set()
        whom: tuple[Optional[str], Optional[str]] = (None, None)
        if (noun.group("pet") or "").lower() in ("kesayangan", "sayang"):
            tags.add("intimate")
        position = noun.end()
        going = True
        while going:
            going = False
            for tag, pattern in grammar.modifiers:
                # "panggilannya Cinta" gives a name, "panggilan Cinta" asks for one
                if tag == "of" and (not of_allowed or "them" in tags):
                    continue
                match = pattern.match(sentence, position)
                if match is None:
                    continue
                tags.add(tag)
                if any(_whom(match)):
                    whom = _whom(match)
                if (tag == "for" and not any(_whom(match))) or match.group(0).lower().endswith("nya"):
                    tags.add("them")
                position, going = match.end(), True
                break
        if "for_me" in tags:
            return None
        strong = _STRONG_LINK_RE.search(left)
        if strong is not None:
            name = read_name_before(sentence, clause_start + strong.start())
            if name is not None:
                return tags, whom, position, name, True
        link = _LINK_RE.match(sentence, position)
        name = read_name(sentence, link.end() if link else position)
        if name is not None:
            return tags, whom, position, name, False
    return None


def _read_full_names(sentence: str, known: str) -> list[NameStatement]:
    """"nama lengkapnya X", "nama panjang aslinya X", "X itu nama lengkapnya"."""
    grammar = _grammar(known)
    found: list[NameStatement] = []
    for noun in _FULL_NAME_RE.finditer(sentence):
        clause_start, left = _clause(sentence, noun.start())
        if (noun.group("suffix") or "").lower() in ("ku", "mu") or _NOT_RE.search(left):
            continue
        position = noun.end()
        whose = grammar.full_name_of.match(sentence, position)
        about_tuple: tuple[Optional[str], Optional[str]] = (None, None)
        if whose is not None:
            if whose.group("self"):
                continue
            if whose.groupdict().get("capital"):
                cap = whose.group("capital").strip()
                if cap.lower() in _FUNCTION_WORDS or cap.lower() in _ORDINARY_WORDS:
                    continue
                about_tuple = (cap, None)
            else:
                about_tuple = _whom(whose)
            position = whose.end()
        strong = _STRONG_LINK_RE.search(left)
        reverse = read_name_before(sentence, clause_start + strong.start()) if strong is not None else None
        link = _LINK_RE.match(sentence, position)
        forward = None
        if reverse is None:
            forward = read_name(sentence, link.end() if link else position, whole_lower_case=True)
        read = reverse or forward
        if read is None or (noun.group("bare") and " " not in read[0]):
            continue
        name, name_start, name_end = read
        start, end = min(name_start, noun.start()), max(name_end, position)
        if is_told_as_fact(sentence, start, end):
            found.append(NameStatement(NameKind.FULL, name, start, end, *about_tuple))
    return found


def _read_english(sentence: str, known: str) -> list[NameStatement]:
    _ = known
    found: list[NameStatement] = []
    for kind, pattern in _ENGLISH:
        for match in pattern.finditer(sentence):
            read = read_name(sentence, match.end(), whole_lower_case=kind is NameKind.FULL)
            if read is not None and is_told_as_fact(sentence, match.start(), read[2]):
                found.append(NameStatement(kind, read[0], match.start(), read[2]))
    return found
